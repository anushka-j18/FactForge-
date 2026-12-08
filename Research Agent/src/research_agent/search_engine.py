"""Zero-Cost Web Search Engine using DuckDuckGo with Domain Diversity Filtering."""

from __future__ import annotations
import logging
import re
import time
from typing import List, Optional
from datetime import datetime, timezone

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


class DuckDuckGoSearcher:
    """Executes live web searches via DuckDuckGo and enforces domain diversity."""

    def __init__(self, scraper: Optional[ContentScraper] = None, max_per_domain: int = 2):
        self.scraper = scraper or ContentScraper()
        self.max_per_domain = max_per_domain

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
            "comparing", "describe", "list", "determine", "explain",
            "if", "whether", "exist", "by", "at", "as", "offered", "awards",
            "educational", "status", "nature", "types", "kind", "legally"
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

        if len(ordered_words) >= 2:
            return " ".join(ordered_words)
        return query

    def search_query(self, query: str, max_results: int = 10, retries: int = 3) -> List[dict]:
        """Queries DuckDuckGo with exponential backoff retry logic."""
        if DDGS is None:
            logger.error("ddgs or duckduckgo_search is not installed.")
            return []

        for attempt in range(1, retries + 1):
            try:
                with DDGS() as ddgs:
                    results = list(ddgs.text(query, max_results=max_results))
                    if results:
                        return results
            except Exception as e:
                wait_time = 1.5 ** attempt
                logger.warning(f"DuckDuckGo search attempt {attempt} failed: {e}. Backing off {wait_time:.1f}s")
                time.sleep(wait_time)

        logger.error(f"Failed to retrieve results for query: '{query}' after {retries} attempts.")
        return []

    def filter_by_domain_diversity(self, raw_results: List[dict], target_n: int) -> List[dict]:
        """Filters search results to ensure no single domain monopolizes the evidence pool."""
        domain_counts: dict[str, int] = {}
        filtered_results: List[dict] = []

        blocked_keywords = [
            "ilovepdf", "adobe.com", "merriam-webster", "cambridge.org",
            "dictionary.com", "thesaurus.com", "grammarly.com", "britishcouncil.org",
            "obsproject.com", "youtube.com", "support.google.com", "xnxx.com",
            "pornhub", "xvideos", "pinterest.com", "kindle.amazon.com", "read.amazon.com",
            "instagram.com", "facebook.com", "hacksnation.com"
        ]

        for item in raw_results:
            url = item.get("href", "")
            if not url:
                continue

            domain = self.scraper.extract_domain(url)
            if not domain:
                continue

            # Filter out non-technical utility, grammar, forum, login, and adult sites
            if any(blocked in domain for blocked in blocked_keywords) or "/login" in url.lower():
                continue

            current_count = domain_counts.get(domain, 0)
            if current_count >= self.max_per_domain:
                continue

            domain_counts[domain] = current_count + 1
            filtered_results.append(item)

            if len(filtered_results) >= target_n:
                break

        return filtered_results

    def _extract_target_entities(self, query: str) -> List[str]:
        """Extracts proper/named entities from a query for page-relevance checking."""
        import re
        generic = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "is", "are", "was", "were", "do", "does", "did", "can", "could",
            "describe", "list", "determine", "explain", "compare", "between",
            "in", "on", "at", "for", "the", "a", "an"
        }
        tokens = re.findall(r'\b[A-Za-z0-9][A-Za-z0-9\.\-]*\b', query)
        entities: List[str] = []
        for idx, tok in enumerate(tokens):
            low = tok.lower()
            if low in generic:
                continue
            if (tok.isupper() and len(tok) >= 2) or any(c.isupper() for c in tok[1:]) or (idx > 0 and tok[0].isupper() and len(tok) >= 3):
                if low not in entities:
                    entities.append(low)
        return entities

    def _page_matches_entities(self, text: str, entities: List[str]) -> int:
        """Returns count of distinct whole-word target entities found in text."""
        import re
        if not entities:
            return 1
        t_low = text.lower()
        return sum(1 for ent in entities if re.search(rf'\b{re.escape(ent)}\b', t_low))

    def _is_strong_entity_match(self, url: str, title: str, raw_text: str, entities: List[str], competing: bool) -> bool:
        """Verifies that a page is genuinely about the target entity (prevents parent/child campus confusion)."""
        if not entities:
            return True
        haystack = f"{title} {raw_text}".lower()
        match_count = self._page_matches_entities(haystack, entities)
        if match_count == 0:
            return False
        if len(entities) >= 2 and not competing:
            if match_count < 2:
                return False
            # Ensure compound entity (e.g. "VIT Bhopal") is actually the page subject, not a footer link on vit.ac.in
            title_url = f"{title} {url}".lower()
            if self._page_matches_entities(title_url, entities[:2]) >= 2:
                return True
            phrase_hits = len(re.findall(rf'\b{re.escape(entities[0])}[\s\-_]+{re.escape(entities[1])}\b', haystack))
            return phrase_hits >= 2
        return True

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

        target_entities = self._extract_target_entities(sub_question)
        competing = any(
            re.search(rf'\b{re.escape(e1)}\b\s+(?:vs\.?|versus|or)\s+\b{re.escape(e2)}\b', sub_question.lower())
            for e1 in target_entities for e2 in target_entities if e1 != e2
        )
        raw_results = self.search_query(search_keywords, max_results=max(12, n * 5))
        if not raw_results:
            logger.warning(f"No search results returned for: {sub_question}")
            return []

        diverse_candidates = self.filter_by_domain_diversity(raw_results, target_n=len(raw_results))

        sources: List[Source] = []
        partial_backup_sources: List[Source] = []
        idx = start_index

        def _scrape_candidates(candidates: List[dict]) -> None:
            nonlocal idx
            for candidate in candidates:
                if len(sources) >= n:
                    break
                url = candidate.get("href", "")
                snippet_title = candidate.get("title", "")
                domain = self.scraper.extract_domain(url)

                title, raw_text, published_date = self.scraper.scrape_url(url)
                if not raw_text or len(raw_text.strip()) < 80:
                    continue

                final_title = title or snippet_title or domain
                haystack = f"{final_title} {raw_text}"
                match_count = self._page_matches_entities(haystack, target_entities)

                if target_entities and match_count == 0:
                    logger.debug(f"Skipping off-topic search candidate {url} (no target entities {target_entities})")
                    continue

                source = Source(
                    source_id=f"SRC-{idx:03d}",
                    url=url,
                    domain=domain,
                    title=final_title,
                    published_date=published_date,
                    raw_text=raw_text,
                    fetched_at=datetime.now(timezone.utc).isoformat(),
                    is_independent=True,
                    sub_question_id=sub_question_id
                )

                if not self._is_strong_entity_match(url, final_title, raw_text, target_entities, competing):
                    partial_backup_sources.append(source)
                    continue

                idx += 1
                sources.append(source)

        _scrape_candidates(diverse_candidates)

        # Fallback: if < n strong entity-matched sources were found, try a simplified entity-focused query
        if len(sources) < n and target_entities:
            skip_fb = set(target_entities) | {"vs", "versus", "or", "and", "school"}
            fallback_terms = [w for w in search_keywords.split() if w.lower() not in skip_fb][:2]
            if not fallback_terms and "school" in search_keywords.lower():
                fallback_terms = ["school"]
            fallback_query = " ".join([t.upper() if len(t) <= 4 else t.title() for t in target_entities[:2]] + fallback_terms)
            if fallback_query.lower() != search_keywords.lower():
                logger.info(f"Running focused fallback search: '{fallback_query}'")
                fb_raw = self.search_query(fallback_query, max_results=max(10, n * 4))
                if fb_raw:
                    seen_urls = {s.url for s in sources} | {s.url for s in partial_backup_sources}
                    fb_candidates = [
                        c for c in self.filter_by_domain_diversity(fb_raw, target_n=len(fb_raw))
                        if c.get("href") not in seen_urls
                    ]
                    _scrape_candidates(fb_candidates)

        # Fill any remaining slots with partial entity matches only if primary entity (target_entities[0]) is present
        for backup in partial_backup_sources:
            if len(sources) >= n:
                break
            if target_entities and not re.search(rf'\b{re.escape(target_entities[0])}\b', f"{backup.title} {backup.raw_text}".lower()):
                continue
            backup.source_id = f"SRC-{idx:03d}"
            idx += 1
            sources.append(backup)

        return sources


def search_sources(sub_question: str, n: int = 5) -> List[Source]:
    """1.5 Deliverable: search_sources(sub_question: str, n: int = 5) -> list[Source]"""
    searcher = DuckDuckGoSearcher()
    return searcher.search_and_scrape(sub_question=sub_question, n=n)
