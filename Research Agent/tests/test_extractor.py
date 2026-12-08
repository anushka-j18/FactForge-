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


def test_sentence_level_alignment_rejects_mismatched_quotes():
    """Ensures claims with ungrounded numbers, rival entities, or marketing quotes are rejected."""
    from unittest.mock import MagicMock

    source = Source(
        source_id="SRC-VIT",
        url="https://vitbhopal.ac.in/",
        domain="vitbhopal.ac.in",
        title="VIT Bhopal University",
        raw_text=(
            "Admissions 2027-28 are open. At VIT Bhopal, curiosity transforms into innovation through hands-on learning. "
            "VIT Bhopal University is a private university established in 2017 in Madhya Pradesh. "
            "VIT Vellore is a deemed university established in Tamil Nadu. "
            "SAGE University Bhopal offers B.Tech Artificial Intelligence."
        ),
        fetched_at="2026-12-06T00:00:00Z",
    )
    mock_llm = MagicMock()
    mock_llm.generate_json.return_value = {
        "claims": [
            # 1. Ungrounded year (1984 not in quote)
            {
                "claim": "VIT Bhopal was founded in 1984 by Vellore Engineering College.",
                "quote": "At VIT Bhopal, curiosity transforms into innovation through hands-on learning.",
            },
            # 2. Sibling campus (VIT Vellore instead of VIT Bhopal)
            {
                "claim": "VIT Vellore is a deemed university established in Tamil Nadu.",
                "quote": "VIT Vellore is a deemed university established in Tamil Nadu.",
            },
            # 3. Rival institution (SAGE University)
            {
                "claim": "SAGE University Bhopal offers B.Tech Artificial Intelligence.",
                "quote": "SAGE University Bhopal offers B.Tech Artificial Intelligence.",
            },
            # 4. Cleanly aligned claim & quote
            {
                "claim": "VIT Bhopal University is a private university established in 2017 in Madhya Pradesh.",
                "quote": "VIT Bhopal University is a private university established in 2017 in Madhya Pradesh.",
            },
        ]
    }
    extractor = ClaimExtractor(llm_client=mock_llm)
    claims = extractor.extract(source, "What type of institution is VIT Bhopal?")
    assert len(claims) == 1
    assert "established in 2017" in claims[0].claim_text


def test_select_relevant_passage_surfaces_deep_degree_details():
    """Ensures synonym-aware chunk selection pulls deep degree/status sections into context."""
    extractor = ClaimExtractor(llm_client=MockLLMClient())
    filler = "General campus life event announcement without specific academic metrics. " * 140
    target_section = (
        "VIT Bhopal University offers undergraduate B.Tech and BBA programmes as well as "
        "postgraduate M.Tech, M.Sc, and Ph.D degrees approved by UGC in 2017."
    )
    long_text = filler + "\n" + target_section + "\n" + filler
    snippet = extractor._select_relevant_passage(
        long_text, "What courses and degrees does VIT Bhopal offer?"
    )
    assert "B.Tech" in snippet
    assert "postgraduate M.Tech" in snippet


def test_ollama_client_prefers_stronger_exact_tag_over_factforge(monkeypatch):
    """Ensures OllamaClient avoids tag mismatch and prefers stronger installed models by default."""
    from src.research_agent.llm.local_ollama import OllamaClient

    client = OllamaClient()
    monkeypatch.setattr(client, "get_available_models", lambda: ["qwen2.5:3b", "factforge-model:latest"])
    assert client._resolve_model() == "qwen2.5:3b"

    explicit = OllamaClient(model="factforge-model")
    monkeypatch.setattr(explicit, "get_available_models", lambda: ["qwen2.5:3b", "factforge-model:latest"])
    assert explicit._resolve_model() == "factforge-model"
