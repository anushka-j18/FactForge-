"""Zero-Cost Web Search Engine using DuckDuckGo with Domain Diversity Filtering."""

from __future__ import annotations
import logging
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
            "comparing"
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
            "pornhub", "xvideos", "pinterest.com", "kindle.amazon.com", "read.amazon.com"
        ]

        for item in raw_results:
            url = item.get("href", "")
            if not url:
                continue

            domain = self.scraper.extract_domain(url)
            if not domain:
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

        diverse_candidates = self.filter_by_domain_diversity(raw_results, target_n=n)

        sources: List[Source] = []
        idx = start_index

        for candidate in diverse_candidates:
            url = candidate.get("href", "")
            snippet_title = candidate.get("title", "")
            domain = self.scraper.extract_domain(url)

            title, raw_text, published_date = self.scraper.scrape_url(url)

            if not raw_text or len(raw_text.strip()) < 80:
                continue

            final_title = title or snippet_title or domain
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
