"""Regression tests for ResearchAgent source reuse and single-scrape deduplication."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.schemas import Claim, Source
from src.research_agent.scraper import ContentScraper
from src.research_agent.search_engine import DuckDuckGoSearcher


class _StubDecomposer:
    def __init__(self, sub_questions: List[str]):
        self._sub_questions = sub_questions

    def decompose(self, question: str) -> List[str]:
        return list(self._sub_questions)


class _FacetAwareExtractor:
    """Extracts claims matching the active sub-question topic from a Source."""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, str, str]] = []

    def extract(
        self,
        source: Source,
        sub_question: str,
        sub_question_id: str = "SUB-001",
        claim_start_idx: int = 1,
    ) -> List[Claim]:
        self.calls.append((source.source_id, sub_question_id, sub_question))
        claims: List[Claim] = []
        idx = claim_start_idx
        lower_sq = sub_question.lower()

        if "performance" in lower_sq and "latency" in source.raw_text.lower():
            quote = "PostgreSQL delivers predictable read latency under indexed workloads."
            if quote in source.raw_text:
                claims.append(
                    Claim(
                        claim_id=f"CLM-{idx:03d}",
                        sub_question_id=sub_question_id,
                        source_id=source.source_id,
                        claim_text=quote,
                        exact_quote=quote,
                    )
                )
                idx += 1

        if "consistency" in lower_sq and "acid" in source.raw_text.lower():
            quote = "PostgreSQL enforces strict ACID transactions across multi-row operations."
            if quote in source.raw_text:
                claims.append(
                    Claim(
                        claim_id=f"CLM-{idx:03d}",
                        sub_question_id=sub_question_id,
                        source_id=source.source_id,
                        claim_text=quote,
                        exact_quote=quote,
                    )
                )
                idx += 1

        if "scalability" in lower_sq and "sharding" in source.raw_text.lower():
            quote = "MongoDB supports native horizontal sharding for high-write scaling."
            if quote in source.raw_text:
                claims.append(
                    Claim(
                        claim_id=f"CLM-{idx:03d}",
                        sub_question_id=sub_question_id,
                        source_id=source.source_id,
                        claim_text=quote,
                        exact_quote=quote,
                    )
                )
                idx += 1

        return claims


class _FakeScraper(ContentScraper):
    def __init__(self, pages: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]]):
        super().__init__()
        self.pages = pages
        self.scrape_calls: List[str] = []

    def scrape_url(self, url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        self.scrape_calls.append(url)
        return self.pages.get(url, (None, None, None))


def _build_searcher(
    search_map: Dict[str, List[Dict[str, str]]],
    scraper: _FakeScraper,
) -> DuckDuckGoSearcher:
    searcher = DuckDuckGoSearcher(scraper=scraper, max_per_domain=3)
    cleaned_map = {
        searcher.clean_search_query(raw_sq): items
        for raw_sq, items in search_map.items()
    }

    def _fake_search_query(query: str, max_results: int = 10) -> List[Dict[str, str]]:
        if query in search_map:
            return list(search_map[query])
        return list(cleaned_map.get(query, []))

    searcher.search_query = _fake_search_query  # type: ignore[method-assign]
    return searcher


def test_shared_url_across_subquestions_scraped_once_and_reused_without_duplicate_sources():
    shared_url = "https://dbguide.example.org/postgres-vs-mongo"
    shared_url_variant = "https://dbguide.example.org/postgres-vs-mongo/#consistency"
    mongo_url = "https://scale.example.org/mongo-sharding"

    shared_text = (
        "PostgreSQL delivers predictable read latency under indexed workloads. "
        "Furthermore, PostgreSQL enforces strict ACID transactions across multi-row operations. "
        "It powers modern transactional systems."
    )
    mongo_text = (
        "MongoDB supports native horizontal sharding for high-write scaling. "
        "It scales across distributed clusters and multi-region deployments."
    )

    scraper = _FakeScraper(
        pages={
            shared_url: ("Postgres vs Mongo Guide", shared_text, "2026-01-10"),
            shared_url_variant: ("Postgres vs Mongo Guide", shared_text, "2026-01-10"),
            mongo_url: ("MongoDB Sharding Architecture", mongo_text, "2026-01-11"),
        }
    )

    search_map = {
        "PostgreSQL performance benchmark": [
            {"href": shared_url, "title": "Postgres vs Mongo Guide"},
        ],
        "MongoDB horizontal scalability": [
            {"href": mongo_url, "title": "MongoDB Sharding Architecture"},
        ],
        "PostgreSQL data consistency ACID": [
            {"href": shared_url_variant, "title": "Postgres vs Mongo Guide"},
        ],
    }

    searcher = _build_searcher(search_map, scraper)
    extractor = _FacetAwareExtractor()
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=searcher,
        extractor=extractor,
        decomposer=_StubDecomposer(
            [
                "PostgreSQL performance benchmark?",
                "MongoDB horizontal scalability?",
                "PostgreSQL data consistency ACID?",
            ]
        ),
        default_sources_per_sq=2,
    )

    output = agent.run("Compare PostgreSQL and MongoDB performance, scalability, and data consistency.")

    # Shared URL (including fragment variant) scraped only once total.
    shared_scrapes = [u for u in scraper.scrape_calls if u.startswith(shared_url)]
    assert len(shared_scrapes) == 1
    assert scraper.scrape_calls == [shared_url, mongo_url]

    # Output contains zero duplicate Source records and contiguous SRC IDs.
    assert [s.source_id for s in output.sources] == ["SRC-001", "SRC-002"]
    assert [s.url for s in output.sources] == [shared_url, mongo_url]
    # Original source provenance stays tied to SUB-001 and is not mutated on reuse.
    assert output.sources[0].sub_question_id == "SUB-001"
    assert output.sources[1].sub_question_id == "SUB-002"

    # Claims extracted for all three sub-questions, with SUB-003 reusing SRC-001 cleanly.
    claims_by_sq = {
        sq: [c for c in output.extracted_claims if c.sub_question_id == sq]
        for sq in ["SUB-001", "SUB-002", "SUB-003"]
    }
    assert len(claims_by_sq["SUB-001"]) == 1
    assert len(claims_by_sq["SUB-002"]) == 1
    assert len(claims_by_sq["SUB-003"]) == 1

    assert claims_by_sq["SUB-001"][0].source_id == "SRC-001"
    assert claims_by_sq["SUB-002"][0].source_id == "SRC-002"
    assert claims_by_sq["SUB-003"][0].source_id == "SRC-001"
    assert "ACID transactions" in claims_by_sq["SUB-003"][0].claim_text

    # Irrelevant sources were NOT forced into unrelated sub-questions (mongo_url not passed to SUB-003).
    assert ("SRC-002", "SUB-003", "PostgreSQL data consistency ACID?") not in extractor.calls


def test_duplicate_urls_within_same_subquestion_not_extracted_twice():
    url_a = "https://docs.example.com/postgres"
    url_a_slash = "https://docs.example.com/postgres/"
    text_a = (
        "PostgreSQL delivers predictable read latency under indexed workloads. "
        "It also handles complex analytical joins reliably in production."
    )
    scraper = _FakeScraper(
        pages={
            url_a: ("Docs A", text_a, None),
            url_a_slash: ("Docs A", text_a, None),
        }
    )
    search_map = {
        "PostgreSQL performance benchmark": [
            {"href": url_a, "title": "Docs A"},
            {"href": url_a_slash, "title": "Docs A Slash"},
        ]
    }
    searcher = _build_searcher(search_map, scraper)
    extractor = _FacetAwareExtractor()
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=searcher,
        extractor=extractor,
        decomposer=_StubDecomposer(["PostgreSQL performance benchmark?"]),
        default_sources_per_sq=2,
    )

    output = agent.run("How fast is PostgreSQL?")

    assert len(scraper.scrape_calls) == 1
    assert len(output.sources) == 1
    assert len(extractor.calls) == 1
    assert len(output.extracted_claims) == 1
    assert output.extracted_claims[0].sub_question_id == "SUB-001"
    assert output.extracted_claims[0].source_id == "SRC-001"


def test_source_ids_stay_contiguous_when_reused_source_precedes_new_source():
    shared_url = "https://shared.example.org/overview"
    new_url = "https://new.example.org/consistency"

    scraper = _FakeScraper(
        pages={
            shared_url: (
                "Overview",
                "PostgreSQL delivers predictable read latency under indexed workloads. This holds across production traffic.",
                None,
            ),
            new_url: (
                "Consistency",
                "PostgreSQL enforces strict ACID transactions across multi-row operations. Relational schemas rely on this.",
                None,
            ),
        }
    )
    search_map = {
        "PostgreSQL performance benchmark": [{"href": shared_url, "title": "Overview"}],
        "PostgreSQL consistency guarantees": [
            {"href": shared_url, "title": "Overview"},
            {"href": new_url, "title": "Consistency"},
        ],
    }
    searcher = _build_searcher(search_map, scraper)
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=searcher,
        extractor=_FacetAwareExtractor(),
        decomposer=_StubDecomposer(
            ["PostgreSQL performance benchmark?", "PostgreSQL consistency guarantees?"]
        ),
        default_sources_per_sq=2,
    )

    output = agent.run("Benchmark and consistency?")

    assert [s.source_id for s in output.sources] == ["SRC-001", "SRC-002"]
    assert [s.url for s in output.sources] == [shared_url, new_url]
    sub2_claims = [c for c in output.extracted_claims if c.sub_question_id == "SUB-002"]
    assert len(sub2_claims) == 1
    assert sub2_claims[0].source_id == "SRC-002"


def test_handles_failed_scrapes_short_text_and_empty_search_results_safely():
    failed_url = "https://broken.example.org/timeout"
    short_url = "https://tiny.example.org/stub"
    valid_url = "https://valid.example.org/acid"

    scraper = _FakeScraper(
        pages={
            failed_url: (None, None, None),
            short_url: ("Stub", "Too short.", None),
            valid_url: (
                "Valid ACID Doc",
                "PostgreSQL enforces strict ACID transactions across multi-row operations. Serializable isolation is supported.",
                None,
            ),
        }
    )
    search_map = {
        "Empty search topic": [],
        "PostgreSQL data consistency guarantees": [
            {"href": failed_url, "title": "Broken"},
            {"href": short_url, "title": "Tiny"},
            {"href": valid_url, "title": "Valid ACID Doc"},
        ],
    }
    searcher = _build_searcher(search_map, scraper)
    extractor = _FacetAwareExtractor()
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=searcher,
        extractor=extractor,
        decomposer=_StubDecomposer(
            ["Empty search topic?", "PostgreSQL data consistency guarantees?"]
        ),
        default_sources_per_sq=3,
    )

    output = agent.run("Empty and consistency?")

    assert [s.source_id for s in output.sources] == ["SRC-001"]
    assert [s.url for s in output.sources] == [valid_url]
    assert len(output.extracted_claims) == 1
    assert output.extracted_claims[0].sub_question_id == "SUB-002"
    assert output.extracted_claims[0].source_id == "SRC-001"
