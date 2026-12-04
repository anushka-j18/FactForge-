"""Unit tests for Claim Extraction Module (1.3 Deliverable)."""

import pytest
from src.research_agent.schemas import Source, Claim
from src.research_agent.claim_extractor import ClaimExtractor, extract_claims
from src.research_agent.llm.mock_llm import MockLLMClient


@pytest.fixture
def sample_source():
    return Source(
        source_id="SRC-001",
        url="https://www.postgresql.org/docs/16/runtime-config-wal.html",
        domain="postgresql.org",
        title="PostgreSQL 16 Documentation: Write Ahead Log",
        published_date="2023-09-14",
        raw_text="PostgreSQL 16 improves vacuum performance and write concurrency. Specifically, vacuum freezing performance in version 16 reduces index bloat during concurrent writes.",
        fetched_at="2026-09-26T04:45:00Z"
    )


def test_extract_claims_structure(sample_source):
    """Tests that extracted claims have IDs, sub_question IDs, and valid source references."""
    extractor = ClaimExtractor(llm_client=MockLLMClient())
    claims = extractor.extract(
        source=sample_source,
        sub_question="How does PostgreSQL handle write concurrency?",
        sub_question_id="SUB-001"
    )

    assert isinstance(claims, list)
    assert len(claims) > 0
    first_claim = claims[0]

    assert isinstance(first_claim, Claim)
    assert first_claim.claim_id.startswith("CLM-")
    assert first_claim.source_id == sample_source.source_id
    assert first_claim.sub_question_id == "SUB-001"
    assert len(first_claim.claim_text) > 10
    assert len(first_claim.exact_quote) > 5


def test_verbatim_quote_grounding(sample_source):
    """Tests that the extractor verifies that quotes exist in the raw source text."""
    extractor = ClaimExtractor(llm_client=MockLLMClient())

    # Direct match check
    assert extractor.verify_quote_grounding(
        "vacuum freezing performance in version 16 reduces index bloat",
        sample_source.raw_text
    ) is True

    # Hallucinated quote should return False
    assert extractor.verify_quote_grounding(
        "MongoDB is three hundred percent faster than PostgreSQL",
        sample_source.raw_text
    ) is False


def test_extract_claims_deliverable_function(sample_source):
    """Tests the exact function signature extract_claims(source, sub_question)."""
    claims = extract_claims(
        source=sample_source,
        sub_question="What are PostgreSQL vacuum improvements?",
        llm_client=MockLLMClient()
    )
    assert isinstance(claims, list)
    assert len(claims) > 0
    assert all(c.source_id == sample_source.source_id for c in claims)
