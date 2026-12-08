"""Unit tests for Re-Research and Self-Correction Module (1.4 / 1.5 Deliverables)."""

import pytest
from unittest.mock import MagicMock
from src.research_agent.schemas import Source, Claim
from src.research_agent.re_research_handler import ReResearchHandler
from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.claim_extractor import ClaimExtractor
from src.research_agent.search_engine import DuckDuckGoSearcher


@pytest.fixture
def sample_source():
    return Source(
        source_id="SRC-001",
        url="https://www.postgresql.org/docs/16/runtime-config-wal.html",
        domain="postgresql.org",
        title="PostgreSQL 16 Documentation",
        raw_text="PostgreSQL 16 improves vacuum performance and write concurrency. Vacuum freezing performance in version 16 reduces index bloat during concurrent writes.",
        fetched_at="2026-09-26T04:45:00Z"
    )


@pytest.fixture
def sample_claim():
    return Claim(
        claim_id="CLM-001",
        sub_question_id="SUB-001",
        source_id="SRC-001",
        claim_text="PostgreSQL 16 improves vacuum freezing performance to reduce index bloat.",
        exact_quote="Vacuum freezing performance in version 16 reduces index bloat during concurrent writes.",
        confidence_score=0.95
    )


def test_re_research_hallucination_workflow(sample_claim, sample_source):
    """Tests that a flagged hallucination discards the original claim and conducts a broader search from scratch."""
    mock_searcher = MagicMock(spec=DuckDuckGoSearcher)
    mock_searcher.clean_search_query.side_effect = lambda q: q

    fresh_source = Source(
        source_id="SRC-002",
        url="https://postgresql.org/docs/official",
        domain="postgresql.org",
        title="PostgreSQL Official Guide",
        raw_text="PostgreSQL 16 improves vacuum performance and write concurrency across all tables.",
        fetched_at="2026-09-26T04:46:00Z"
    )
    mock_searcher.search_and_scrape.return_value = [fresh_source]

    mock_llm = MockLLMClient()
    extractor = ClaimExtractor(llm_client=mock_llm)

    handler = ReResearchHandler(
        searcher=mock_searcher,
        extractor=extractor,
        llm_client=mock_llm
    )
    handler.register_claim(sample_claim, "How does PostgreSQL handle write concurrency?")

    # Run re_research for hallucination
    new_claims = handler.re_research(
        claim_id="CLM-001",
        reason="hallucination"
    )

    # Verify broader search was triggered
    mock_searcher.search_and_scrape.assert_called_once()
    called_args, called_kwargs = mock_searcher.search_and_scrape.call_args
    assert "guide documentation" in called_kwargs["sub_question"]
    assert called_kwargs["n"] == 3

    assert isinstance(new_claims, list)
    assert len(new_claims) > 0
    assert handler.get_retry_count("CLM-001") == 1


def test_re_research_contradiction_workflow(sample_claim):
    """Tests that a flagged contradiction executes an adversarial tie-breaker search (1-2 sources)."""
    mock_searcher = MagicMock(spec=DuckDuckGoSearcher)
    mock_searcher.clean_search_query.side_effect = lambda q: q

    tie_breaker_source = Source(
        source_id="SRC-901",
        url="https://benchmarks.io/db-comparison",
        domain="benchmarks.io",
        title="PostgreSQL Concurrency Benchmarks",
        raw_text="PostgreSQL 16 improves vacuum performance and write concurrency in enterprise stress tests.",
        fetched_at="2026-09-26T04:47:00Z"
    )
    mock_searcher.search_and_scrape.return_value = [tie_breaker_source]

    mock_llm = MockLLMClient()
    extractor = ClaimExtractor(llm_client=mock_llm)

    handler = ReResearchHandler(
        searcher=mock_searcher,
        extractor=extractor,
        llm_client=mock_llm
    )
    handler.register_claim(sample_claim, "How does PostgreSQL handle write concurrency?")

    # Run re_research for contradiction
    tie_claims = handler.re_research(
        claim_id="CLM-001",
        reason="contradiction"
    )

    # Verify targeted tie-breaking query was triggered
    mock_searcher.search_and_scrape.assert_called_once()
    called_args, called_kwargs = mock_searcher.search_and_scrape.call_args
    assert "benchmark evidence" in called_kwargs["sub_question"]
    assert called_kwargs["n"] == 2
    assert called_kwargs["start_index"] == 900

    assert isinstance(tie_claims, list)
    assert len(tie_claims) > 0
    assert handler.get_retry_count("CLM-001") == 1


def test_re_research_max_retry_cap(sample_claim):
    """Tests that after 2 retries, the claim is capped and returns empty list (permanently unresolved)."""
    mock_searcher = MagicMock(spec=DuckDuckGoSearcher)
    mock_searcher.clean_search_query.side_effect = lambda q: q
    mock_searcher.search_and_scrape.return_value = []

    handler = ReResearchHandler(searcher=mock_searcher, llm_client=MockLLMClient())
    handler.register_claim(sample_claim, "How does PostgreSQL handle write concurrency?")

    # Attempt 1
    res1 = handler.re_research(sample_claim.claim_id, reason="hallucination")
    assert handler.get_retry_count(sample_claim.claim_id) == 1

    # Attempt 2
    res2 = handler.re_research(sample_claim.claim_id, reason="hallucination")
    assert handler.get_retry_count(sample_claim.claim_id) == 2

    # Attempt 3 (Should exceed MAX_RETRIES=2 and be blocked)
    res3 = handler.re_research(sample_claim.claim_id, reason="hallucination")
    assert res3 == []
    # Count remains capped at 2
    assert handler.get_retry_count(sample_claim.claim_id) == 2


def test_research_agent_re_research_integration(sample_claim):
    """Tests ResearchAgent master class delegating re_research call properly."""
    agent = ResearchAgent(llm_client=MockLLMClient())
    agent.re_research_handler.register_claim(sample_claim, "Test sub question")

    # Mock searcher on the agent
    agent.searcher.search_and_scrape = MagicMock(return_value=[])

    claims = agent.re_research(sample_claim.claim_id, reason="contradiction")
    assert isinstance(claims, list)
    assert agent.re_research_handler.get_retry_count(sample_claim.claim_id) == 1


def test_re_research_unique_ids_and_output_payload(sample_claim):
    """Tests that multi-source retries emit unique IDs and full ResearchAgentOutput with Sources."""
    agent = ResearchAgent(llm_client=MockLLMClient())
    agent.re_research_handler.register_claim(sample_claim, "How does PostgreSQL handle write concurrency?")

    src_a = Source(
        source_id="SRC-900",
        url="https://benchmarks.io/pg-1",
        domain="benchmarks.io",
        title="PG Concurrency 1",
        raw_text="PostgreSQL 16 improves vacuum performance and write concurrency under heavy OLTP load.",
        fetched_at="2026-09-26T04:47:00Z"
    )
    src_b = Source(
        source_id="SRC-901",
        url="https://dbweekly.org/pg-2",
        domain="dbweekly.org",
        title="PG Concurrency 2",
        raw_text="PostgreSQL 16 improves vacuum performance and write concurrency across partitioned tables.",
        fetched_at="2026-09-26T04:48:00Z"
    )
    agent.searcher.search_and_scrape = MagicMock(return_value=[src_a, src_b])

    retry_payload = agent.re_research_output(
        claim_id=sample_claim.claim_id,
        reason="contradiction",
        original_query="Is PostgreSQL or MongoDB better for SaaS?"
    )

    assert retry_payload.is_re_research is True
    assert retry_payload.attempt_number == 2
    assert len(retry_payload.sources) == 2
    assert len(retry_payload.extracted_claims) >= 2
    assert all(s.sub_question_id == sample_claim.sub_question_id for s in retry_payload.sources)

    # Ensure strictly unique IDs and valid foreign keys (matches Sanjana's ResearchDataValidator)
    source_ids = [s.source_id for s in retry_payload.sources]
    claim_ids = [c.claim_id for c in retry_payload.extracted_claims]
    sub_q_ids = {sq.sub_question_id for sq in retry_payload.sub_questions}

    assert len(source_ids) == len(set(source_ids))
    assert len(claim_ids) == len(set(claim_ids))
    for claim in retry_payload.extracted_claims:
        assert claim.source_id in set(source_ids)
        assert claim.sub_question_id in sub_q_ids

