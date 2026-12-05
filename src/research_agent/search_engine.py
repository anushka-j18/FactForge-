"""Zero-Cost Web Search Engine using DuckDuckGo with Domain Diversity Filtering."""

from __future__ import annotations
import logging
import time
from typing import Dict, List, Optional, Tuple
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
    """Executes live web searches via DuckDuckGo and enforces domain diversity."""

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
        """Queries DuckDuckGo with bounded retry/backoff and query-level caching."""
        if DDGS is None:
            logger.error("ddgs or duckduckgo_search is not installed.")
            return []

        cache_key = (query or "").strip().lower()
        if cache_key and cache_key in self._search_cache:
            cached_results, is_exhausted = self._search_cache[cache_key]
            if is_exhausted or len(cached_results) >= max_results:
                return list(cached_results)[:max_results]

        max_attempts = max(1, self.search_retries if retries is None else int(retries))
        for attempt in range(1, max_attempts + 1):
            try:
                with DDGS() as ddgs:
                    results = list(ddgs.text(query, max_results=max_results))
                    if results:
                        if cache_key:
                            self._search_cache[cache_key] = (list(results), len(results) < max_results)
                        return results
            except Exception as e:
                if attempt < max_attempts:
                    wait_time = min(1.25 ** attempt, 2.0)
                    logger.warning(
                        f"DuckDuckGo search attempt {attempt}/{max_attempts} failed: {e}. Backing off {wait_time:.1f}s"
                    )
                    time.sleep(wait_time)
                else:
                    logger.warning(f"DuckDuckGo search attempt {attempt}/{max_attempts} failed: {e}.")

        logger.warning(f"No usable search results for query: '{query}' after {max_attempts} attempt(s).")
        if cache_key:
            self._search_cache[cache_key] = ([], True)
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
        sub_question_id: Optional[str] = None
    ) -> List[Source]:
        """Searches DuckDuckGo for the sub_question, scrapes clean text, and returns structured Sources."""
        search_keywords = self.clean_search_query(sub_question)
        logger.info(f"Searching web for sub-question: '{sub_question}' (keywords: '{search_keywords}', target: {n})")

        # Request at least 10 candidates so diversity and broken-link filtering always have backups
        raw_results = self.search_query(search_keywords, max_results=max(10, n * 4))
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
