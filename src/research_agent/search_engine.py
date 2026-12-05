"""Zero-Cost Web Search Engine using DuckDuckGo with Domain Diversity Filtering."""

from __future__ import annotations
import inspect
import logging
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

import ssl

try:
    import ddgs.http_client2
    def _safe_ssl_context(verify):
        return ssl.create_default_context(cafile=verify if isinstance(verify, str) else None)
    ddgs.http_client2._get_random_ssl_context = _safe_ssl_context
except Exception:
    pass

from .schemas import Source
from .scraper import ContentScraper

logger = logging.getLogger(__name__)


def normalize_url(url: str) -> str:
    """Normalize a URL for deduplication while preserving query parameters."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/" if parsed.path else ""
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


class DuckDuckGoSearcher:
    """Executes live web searches via DuckDuckGo with multi-backend fallback and domain filtering."""

    _FALLBACK_BACKENDS: Tuple[str, ...] = ("auto", "duckduckgo", "brave", "wikipedia")

    def __init__(
        self,
        scraper: Optional[ContentScraper] = None,
        max_per_domain: int = 2,
        search_retries: int = 2,
    ):
        self.scraper = scraper or ContentScraper()
        self.max_per_domain = max_per_domain
        self.search_retries = max(1, int(search_retries))
        self._scrape_cache: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]] = {}
        self._search_cache: Dict[str, Tuple[List[dict], bool]] = {}
        self.last_search_status: str = "idle"
        self.last_search_error: Optional[str] = None
        self.search_events: List[Dict[str, Any]] = []

    @staticmethod
    def _classify_search_error(exc: Exception) -> str:
        """Categorize provider exceptions into distinct search failure classes."""
        name = type(exc).__name__.lower()
        msg = str(exc).lower()
        combined = f"{name} {msg}"
        if "timeout" in combined or "timed out" in combined:
            return "timeout"
        if any(
            tok in combined
            for tok in ("429", "202", "rate limit", "ratelimit", "too many requests")
        ):
            return "rate_limited"
        if any(
            tok in combined
            for tok in (
                "connecterror",
                "connection",
                "refused",
                "ssl",
                "tls",
                "dns",
                "nodename",
                "name or service",
                "network",
            )
        ):
            return "connection_error"
        return "provider_error"

    @staticmethod
    def _supports_backend_kwarg(text_fn: Any) -> bool:
        try:
            sig = inspect.signature(text_fn)
        except (TypeError, ValueError):
            return False
        params = sig.parameters
        if "backend" in params:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def clean_search_query(self, query: str) -> str:
        """Strips conversational fluff words and front-loads primary entities for targeted technical retrieval."""
        import re
        fluff = {
            "what", "are", "the", "key", "is", "of", "and", "that", "make",
            "them", "suitable", "for", "in", "terms", "how", "do", "does",
            "can", "why", "a", "an", "specific", "scenarios", "where",
            "should", "be", "considered", "when", "evaluating", "it",
            "impact", "their", "suitability", "more", "advantageous",
            "than", "other", "ways", "used", "together", "within",
            "was", "were", "its", "with", "main", "might", "may",
            "one", "preferred", "over", "about", "between", "comes",
            "there", "any", "each", "this", "these", "into", "also",
            "comparing", "did", "become", "became", "gotten", "could", "would",
            "should", "when", "added", "introduced",
        }
        words = [w for w in re.findall(r'[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)*', query) if w.lower() not in fluff]
        if "features" in [w.lower() for w in words] and "overview" not in [w.lower() for w in words]:
            words.append("overview")

        # Front-load primary technical entities (e.g. FastAPI, Django, PostgreSQL) so search engines anchor on them
        entities = []
        regular_words = []
        for w in words:
            if w[0].isupper() or any(c.isupper() for c in w):
                if w not in entities:
                    entities.append(w)
            else:
                regular_words.append(w)
        ordered_words = entities + regular_words

        if len(ordered_words) >= 3:
            return " ".join(ordered_words)
        return query

    def search_query(self, query: str, max_results: int = 10, retries: Optional[int] = None) -> List[dict]:
        """Queries DuckDuckGo with multi-backend fallback, bounded retries, and error classification."""
        self.last_search_status = "idle"
        self.last_search_error = None

        if DDGS is None:
            err_msg = "ddgs or duckduckgo_search is not installed."
            logger.error(err_msg)
            self.last_search_status = "unavailable"
            self.last_search_error = err_msg
            self.search_events.append(
                {
                    "query": query,
                    "status": "unavailable",
                    "error": err_msg,
                    "backends_tried": [],
                    "result_count": 0,
                    "fallback_used": False,
                }
            )
            return []

        cache_key = (query or "").strip().lower()
        if cache_key and cache_key in self._search_cache:
            cached_results, is_exhausted = self._search_cache[cache_key]
            if is_exhausted or len(cached_results) >= max_results:
                self.last_search_status = "ok" if cached_results else "empty_results"
                return list(cached_results)[:max_results]

        max_attempts = max(1, self.search_retries if retries is None else int(retries))
        attempt_errors: List[Dict[str, str]] = []
        backends_tried: List[str] = []
        clean_empty_seen = False

        for attempt in range(1, max_attempts + 1):
            try:
                with DDGS() as ddgs:
                    supports_backend = self._supports_backend_kwarg(ddgs.text)
                    backend_plan: Tuple[Optional[str], ...] = (
                        self._FALLBACK_BACKENDS if supports_backend else (None,)
                    )
                    for idx_b, backend in enumerate(backend_plan):
                        label = backend or "default"
                        backends_tried.append(label)
                        try:
                            if backend is not None:
                                results = list(ddgs.text(query, max_results=max_results, backend=backend))
                            else:
                                results = list(ddgs.text(query, max_results=max_results))
                        except Exception as exc:
                            err_cat = self._classify_search_error(exc)
                            err_detail = f"{type(exc).__name__}: {exc}"
                            attempt_errors.append(
                                {"backend": label, "category": err_cat, "error": err_detail}
                            )
                            logger.warning(
                                f"Search backend '{label}' failed on attempt {attempt}/{max_attempts} "
                                f"[{err_cat}]: {err_detail}"
                            )
                            continue

                        if results:
                            fallback_used = idx_b > 0 or bool(attempt_errors)
                            self.last_search_status = "ok"
                            self.last_search_error = None
                            if cache_key:
                                self._search_cache[cache_key] = (
                                    list(results),
                                    len(results) < max_results,
                                )
                            self.search_events.append(
                                {
                                    "query": query,
                                    "status": "ok",
                                    "error": None,
                                    "backends_tried": backends_tried,
                                    "selected_backend": label,
                                    "fallback_used": fallback_used,
                                    "prior_errors": attempt_errors,
                                    "result_count": len(results),
                                }
                            )
                            return results

                        clean_empty_seen = True
                        # If primary 'auto' yielded [] cleanly without exception, allow one fallback to
                        # 'duckduckgo' before stopping, avoiding extra fan-out on genuinely empty queries.
                        if backend == "auto" and idx_b + 1 < len(backend_plan):
                            continue
                        if not supports_backend or backend != "auto":
                            break
            except Exception as outer_exc:
                err_cat = self._classify_search_error(outer_exc)
                err_detail = f"{type(outer_exc).__name__}: {outer_exc}"
                attempt_errors.append(
                    {"backend": "client", "category": err_cat, "error": err_detail}
                )
                logger.warning(
                    f"Search client initialization/session failed on attempt {attempt}/{max_attempts} "
                    f"[{err_cat}]: {err_detail}"
                )

            if attempt < max_attempts:
                wait_time = min(0.5 * attempt, 1.0)
                time.sleep(wait_time)

        if attempt_errors:
            categories = [e["category"] for e in attempt_errors]
            for preferred in ("connection_error", "rate_limited", "timeout", "provider_error"):
                if preferred in categories:
                    self.last_search_status = preferred
                    break
            else:
                self.last_search_status = "provider_error"
            self.last_search_error = "; ".join(
                f"{e['backend']}[{e['category']}]: {e['error']}" for e in attempt_errors
            )
            logger.warning(
                f"Search failed for query '{query}' after {max_attempts} attempt(s) "
                f"({self.last_search_status}): {self.last_search_error}"
            )
        else:
            self.last_search_status = "empty_results"
            self.last_search_error = None
            logger.warning(f"Genuine empty search results for query: '{query}'.")
            if cache_key and clean_empty_seen:
                self._search_cache[cache_key] = ([], True)

        self.search_events.append(
            {
                "query": query,
                "status": self.last_search_status,
                "error": self.last_search_error,
                "backends_tried": backends_tried,
                "fallback_used": len(set(backends_tried)) > 1,
                "prior_errors": attempt_errors,
                "result_count": 0,
            }
        )
        return []

    def filter_by_domain_diversity(self, raw_results: List[dict], target_n: int) -> List[dict]:
        """Filters search results to ensure no single domain monopolizes the evidence pool."""
        domain_counts: dict[str, int] = {}
        filtered_results: List[dict] = []

        blocked_keywords = [
            "ilovepdf", "adobe.com", "merriam-webster", "cambridge.org",
            "dictionary.com", "thesaurus.com", "grammarly.com", "britishcouncil.org",
            "obsproject.com", "youtube.com", "support.google.com", "xnxx.com",
            "pornhub", "xvideos", "pinterest.com", "kindle.amazon.com", "read.amazon.com"
        ]

        for item in raw_results:
            url = item.get("href", "")
            if not url:
                continue

            title = str(item.get("title", "") or "")
            if self._is_index_or_toc_candidate(url, title):
                continue

            domain = self.scraper.extract_domain(url)
            if not domain:
                continue

            if callable(getattr(self.scraper, "is_url_unavailable", None)) and self.scraper.is_url_unavailable(url):
                continue

            # Filter out non-technical utility, grammar, forum, and adult sites
            if any(blocked in domain for blocked in blocked_keywords):
                continue

            current_count = domain_counts.get(domain, 0)
            if current_count >= self.max_per_domain:
                continue

            domain_counts[domain] = current_count + 1
            filtered_results.append(item)

            if len(filtered_results) >= target_n:
                break

        return filtered_results

    @staticmethod
    def _is_index_or_toc_candidate(url: str, title: str = "") -> bool:
        """Reject documentation index, table-of-contents, and site search pages."""
        parsed = urlparse((url or "").strip())
        path_low = parsed.path.lower().rstrip("/")
        toc_suffixes = (
            "/contents.html",
            "/genindex.html",
            "/modindex.html",
            "/py-modindex.html",
            "/search.html",
            "/index-all.html",
            "/sitemap",
            "/sitemap.xml",
            "/toc.html",
            "/toc",
        )
        if any(path_low.endswith(suf) for suf in toc_suffixes):
            return True

        title_low = " ".join((title or "").lower().split())
        toc_title_phrases = (
            "documentation contents",
            "table of contents",
            "general index",
            "module index",
            "global module index",
            "site map",
        )
        return any(phrase in title_low for phrase in toc_title_phrases)

    @staticmethod
    def _is_low_value_toc_content(title: str, raw_text: str) -> bool:
        """Filter scraped pages consisting primarily of navigation/TOC headings without prose."""
        if DuckDuckGoSearcher._is_index_or_toc_content_title(title):
            return True
        lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
        if len(lines) < 12:
            return False
        prose_lines = sum(1 for ln in lines if len(ln.split()) >= 9 and ln.endswith("."))
        return prose_lines == 0

    @staticmethod
    def _is_index_or_toc_content_title(title: str) -> bool:
        title_low = " ".join((title or "").lower().split())
        return title_low in {
            "python documentation contents",
            "documentation contents",
            "table of contents",
            "general index",
            "module index",
        }

    def search_and_scrape(
        self,
        sub_question: str,
        n: int = 5,
        start_index: int = 1,
        sub_question_id: Optional[str] = None,
        exclude_urls: Optional[Iterable[str]] = None,
    ) -> List[Source]:
        """Searches DuckDuckGo for the sub_question, scrapes clean text, and returns structured Sources."""
        search_keywords = self.clean_search_query(sub_question)
        logger.info(f"Searching web for sub-question: '{sub_question}' (keywords: '{search_keywords}', target: {n})")

        excluded_norm_urls: Set[str] = {
            normalize_url(u)
            for u in (exclude_urls or ())
            if isinstance(u, str) and u.strip()
        }

        # Request extra candidates when excluding known URLs so target n can still reach unseen pages
        min_fetch = max(10, n * 4 + len(excluded_norm_urls))
        raw_results = self.search_query(search_keywords, max_results=min_fetch)
        if not raw_results:
            logger.warning(f"No search results returned for: {sub_question}")
            return []

        diverse_candidates = self.filter_by_domain_diversity(raw_results, target_n=len(raw_results))

        sources: List[Source] = []
        idx = start_index

        for candidate in diverse_candidates:
            url = candidate.get("href", "")
            snippet_title = candidate.get("title", "")
            domain = self.scraper.extract_domain(url)
            cache_key = normalize_url(url) or url

            if excluded_norm_urls and cache_key in excluded_norm_urls:
                logger.debug(f"Skipping already-evaluated URL during search_and_scrape: {url}")
                continue

            if cache_key in self._scrape_cache:
                title, raw_text, published_date = self._scrape_cache[cache_key]
            else:
                title, raw_text, published_date = self.scraper.scrape_url(url)
                if raw_text and len(raw_text.strip()) >= 80:
                    self._scrape_cache[cache_key] = (title, raw_text, published_date)

            if not raw_text or len(raw_text.strip()) < 80:
                continue

            final_title = title or snippet_title or domain
            if self._is_low_value_toc_content(final_title, raw_text):
                logger.debug(f"Skipping TOC/index page content: {url} ({final_title})")
                continue

            source_id = f"SRC-{idx:03d}"

            source = Source(
                source_id=source_id,
                url=url,
                domain=domain,
                title=final_title,
                published_date=published_date,
                raw_text=raw_text,
                fetched_at=datetime.now(timezone.utc).isoformat(),
                is_independent=True,
                sub_question_id=sub_question_id
            )
            sources.append(source)
            idx += 1

            if len(sources) >= n:
                break

        return sources


def search_sources(sub_question: str, n: int = 5) -> List[Source]:
    """1.5 Deliverable: search_sources(sub_question: str, n: int = 5) -> list[Source]"""
    searcher = DuckDuckGoSearcher()
    return searcher.search_and_scrape(sub_question=sub_question, n=n)
