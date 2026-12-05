"""Offline regression tests for Phase 15: Claim Alignment and Verification Reliability."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from src.data.text_normalization import is_quote_relevant_to_claim
from src.orchestration.confidence import ConfidenceScorer
from src.orchestration.retry_router import RetryRouter
from src.research_agent.claim_extractor import ClaimExtractor
from src.research_agent.llm.base import BaseLLMClient
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.query_decomposer import QueryDecomposer
from src.research_agent.schemas import Source
from src.verification.claim_verifier import ClaimVerifier


class _StubLLM(BaseLLMClient):
    """Deterministic test double returning canned JSON payloads per call."""

    def __init__(self, payload: Dict[str, Any]):
        self.payload = payload

    def is_available(self) -> bool:
        return True

    def generate_json(self, prompt: str, system_prompt: str = "", **kwargs: Any) -> Dict[str, Any]:
        return dict(self.payload)


class _SequenceQwen:
    """Deterministic Qwen test double returning queued responses or raising queued errors."""

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    def __init__(self, responses: List[Any]):
        self._responses = list(responses)
        self.calls: int = 0
        self.prompts: List[str] = []

    def generate_json(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int = 240
    ) -> Dict[str, Any]:
        self.calls += 1
        self.prompts.append(user_prompt)
        idx = min(self.calls - 1, len(self._responses) - 1)
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        return dict(item)


class _NullIndependenceFilter:
    def _encode_texts(self, texts: List[str]):
        raise RuntimeError("No embedding model in offline unit test")


def _make_verifier(qwen: _SequenceQwen) -> ClaimVerifier:
    verifier = ClaimVerifier(qwen_model=qwen)
    verifier.independence_filter = _NullIndependenceFilter()
    return verifier
def _make_source(source_id: str, raw_text: str, title: str = "Python 3.14 Release") -> Source:
    return Source(
        source_id=source_id,
        url=f"https://docs.python.org/3.14/{source_id.lower()}",
        domain="docs.python.org",
        title=title,
        raw_text=raw_text,
    )


# ---------------------------------------------------------------------------
# Priority 1: Symmetric Sub-Question Facet Alignment & Compound Decomposition
# ---------------------------------------------------------------------------


def test_date_subquestion_rejects_unrelated_feature_claims():
    """Date/release sub-questions must keep release-date claims and drop dateless feature noise."""
    raw_text = (
        "Python 3.14.0 Release Date: Oct. 7, 2025. "
        "This is the stable release of Python 3.14.0. "
        "Python 3.14 introduces an experimental just-in-time (JIT) compiler. "
        "Python 3.14 includes official support for free-threaded Python builds."
    )
    source = _make_source("SRC-004", raw_text, title="Python Release Python 3.14.0 | Python.org")
    stub_llm = _StubLLM(
        {
            "claims": [
                {
                    "claim": "Python 3.14 introduces an experimental just-in-time (JIT) compiler.",
                    "quote": "Python 3.14 introduces an experimental just-in-time (JIT) compiler.",
                },
                {
                    "claim": "Python 3.14 includes official support for free-threaded Python builds.",
                    "quote": "Python 3.14 includes official support for free-threaded Python builds.",
                },
                {
                    "claim": "Python 3.14.0 was officially released on Oct. 7, 2025.",
                    "quote": "Python 3.14.0 Release Date: Oct. 7, 2025.",
                },
            ]
        }
    )
    extractor = ClaimExtractor(llm_client=stub_llm)

    claims = extractor.extract(
        source=source,
        sub_question="When did Python 3.14 become officially released?",
        sub_question_id="SUB-002",
        max_claims=3,
    )

    assert len(claims) == 1
    assert "Oct. 7, 2025" in claims[0].claim_text


def test_feature_subquestion_rejects_bare_release_date_claim():
    """Feature sub-questions must still reject bare release-date claims while keeping features."""
    raw_text = (
        "Release Date: Oct. 7, 2025. "
        "Python 3.14 adds deferred evaluation of annotations under PEP 649."
    )
    source = _make_source("SRC-001", raw_text)
    stub_llm = _StubLLM(
        {
            "claims": [
                {
                    "claim": "Python 3.14 was officially released on Oct. 7, 2025.",
                    "quote": "Release Date: Oct. 7, 2025.",
                },
                {
                    "claim": "Python 3.14 adds deferred evaluation of annotations under PEP 649.",
                    "quote": "Python 3.14 adds deferred evaluation of annotations under PEP 649.",
                },
            ]
        }
    )
    extractor = ClaimExtractor(llm_client=stub_llm)

    claims = extractor.extract(
        source=source,
        sub_question="What are the major features introduced in Python 3.14?",
        sub_question_id="SUB-001",
        max_claims=3,
    )

    assert len(claims) == 1
    assert "deferred evaluation of annotations" in claims[0].claim_text


def test_date_fallback_preserves_dateless_mock_source_compatibility():
    """When a fixture source contains zero calendar dates or years, extraction still keeps fallback claims."""
    raw_text = (
        "PostgreSQL 16 improves vacuum performance and introduces parallel full and right outer hash joins."
    )
    source = _make_source("SRC-MOCK", raw_text, title="PostgreSQL 16")
    stub_llm = _StubLLM(
        {
            "claims": [
                {
                    "claim": "PostgreSQL 16 improves vacuum performance.",
                    "quote": "PostgreSQL 16 improves vacuum performance",
                }
            ]
        }
    )
    extractor = ClaimExtractor(llm_client=stub_llm)

    claims = extractor.extract(
        source=source,
        sub_question="When was PostgreSQL 16 released?",
        sub_question_id="SUB-001",
    )

    assert len(claims) == 1


def test_mixed_feature_and_release_query_decomposes_into_separate_subquestions():
    """Compound feature + release-date queries must decompose into distinct single-facet sub-questions."""
    decomposer = QueryDecomposer(llm_client=MockLLMClient())

    mixed = decomposer.decompose(
        "What are the major features introduced in Python 3.14, and when was it officially released?"
    )
    assert len(mixed) == 2
    assert any("feature" in sq.lower() for sq in mixed)
    assert any("when" in sq.lower() or "released" in sq.lower() for sq in mixed)

    narrow = decomposer.decompose("When was Python 3.14 officially released?")
    assert len(narrow) == 1


# ---------------------------------------------------------------------------
# Priority 2: Corrective Quote Retry & Distinctive Quote Filtering
# ---------------------------------------------------------------------------


def test_corrective_retry_recovers_from_empty_evidence_quote():
    """One bounded corrective retry must recover when attempt 1 returns empty evidence_quote."""
    evidence_text = (
        "What's New in Python 3.14\n"
        "PEP 779 officially supports free-threaded Python builds without the Global Interpreter Lock."
    )
    claim_text = "Python 3.14 adds official support for free-threaded Python builds (PEP 779)."
    qwen = _SequenceQwen(
        [
            {
                "verdict": "SUPPORTED",
                "reasoning": "Free-threaded Python is officially supported in 3.14.",
                "evidence_quote": "",
            },
            {
                "verdict": "SUPPORTED",
                "reasoning": "PEP 779 confirms official support for free-threaded Python builds.",
                "evidence_quote": (
                    "PEP 779 officially supports free-threaded Python builds without the Global Interpreter Lock."
                ),
            },
        ]
    )
    verifier = _make_verifier(qwen)

    res = verifier.verify(claim_text, evidence_text, source_title="What's New In Python 3.14")

    assert qwen.calls == 2
    assert "empty evidence_quote" in qwen.prompts[1]
    assert res["verdict"] == "SUPPORTED"
    assert "PEP 779 officially supports free-threaded Python builds" in res["evidence_quote"]


def test_corrective_retry_recovers_from_generic_title_and_non_verbatim_quote():
    """Generic title echoes and '...' spliced quotes trigger one corrective retry and recover cleanly."""
    evidence_text = (
        "What's New in Python 3.14\n"
        "PEP 765 introduces a SyntaxWarning when return, break, or continue exits a finally block."
    )
    claim_text = (
        "PEP 765 disallows control-flow jumps out of a finally block with a SyntaxWarning in Python 3.14."
    )
    qwen = _SequenceQwen(
        [
            {
                "verdict": "SUPPORTED",
                "reasoning": "Supported by release notes.",
                "evidence_quote": "What's New in Python 3.14",
            },
            {
                "verdict": "SUPPORTED",
                "reasoning": "PEP 765 emits a SyntaxWarning for jumps exiting a finally block.",
                "evidence_quote": (
                    "PEP 765 introduces a SyntaxWarning when return, break, or continue exits a finally block."
                ),
            },
        ]
    )
    verifier = _make_verifier(qwen)

    res = verifier.verify(claim_text, evidence_text, source_title="What's New in Python 3.14")

    assert qwen.calls == 2
    assert res["verdict"] == "SUPPORTED"
    assert "PEP 765 introduces a SyntaxWarning" in res["evidence_quote"]

    # Also check spliced "..." non-verbatim recovery
    qwen_spliced = _SequenceQwen(
        [
            {
                "verdict": "SUPPORTED",
                "reasoning": "Spliced quote on attempt 1.",
                "evidence_quote": "PEP 765 introduces ... finally block.",
            },
            {
                "verdict": "SUPPORTED",
                "reasoning": "Exact sentence on attempt 2.",
                "evidence_quote": (
                    "PEP 765 introduces a SyntaxWarning when return, break, or continue exits a finally block."
                ),
            },
        ]
    )
    verifier_spliced = _make_verifier(qwen_spliced)
    res_spliced = verifier_spliced.verify(claim_text, evidence_text)
    assert qwen_spliced.calls == 2
    assert res_spliced["verdict"] == "SUPPORTED"


def test_corrective_retry_failure_stops_at_two_calls_and_preserves_original_error():
    """If the single corrective retry still fails validation, raise ValueError preserving original error."""
    evidence_text = "Python 3.14 adds deferred annotation evaluation under PEP 649."
    qwen = _SequenceQwen(
        [
            {
                "verdict": "SUPPORTED",
                "reasoning": "Claim matches source.",
                "evidence_quote": "Fabricated quote not in evidence.",
            },
            {
                "verdict": "CONTRADICTED",
                "reasoning": "Still broken quote.",
                "evidence_quote": "",
            },
        ]
    )
    verifier = _make_verifier(qwen)

    with pytest.raises(ValueError, match=r"quotation not found.*corrective retry failed.*empty evidence_quote"):
        verifier.verify("Python 3.14 adds deferred annotation evaluation.", evidence_text)

    assert qwen.calls == 2


def test_malformed_json_failure_does_not_trigger_quote_retry():
    """Model/JSON errors must propagate directly without triggering a corrective quote retry."""
    qwen = _SequenceQwen([ValueError("Qwen failed to output valid JSON after retries.")])
    verifier = _make_verifier(qwen)

    with pytest.raises(ValueError, match="valid JSON"):
        verifier.verify("Python 3.14 was released in 2025.", "Python 3.14 released Oct 7, 2025.")

    assert qwen.calls == 1


def test_phase14_generic_header_and_date_only_quotes_are_rejected():
    """Phase 14 generic section headers and unrelated release-date lines must not validate feature claims."""
    # CLM-001 header match
    assert not is_quote_relevant_to_claim(
        "Python 3.14 disallows exit from a finally block with a SyntaxWarning under PEP 765.",
        "What’s New in Python",
        source_title="What's New In Python 3.14",
    )
    # CLM-003 generic title echo
    assert not is_quote_relevant_to_claim(
        "Python 3.14 includes template string literals (t-strings) under PEP 750.",
        "What’s new in Python 3.14",
        source_title="What's new in Python 3.14 — Python 3.14 documentation",
    )
    # CLM-005 JIT feature claim matched only against release-date line
    assert not is_quote_relevant_to_claim(
        "Python 3.14 includes an experimental just-in-time (JIT) compiler in official binaries.",
        "Release date: Oct. 7, 2025\nThis is the stable release of Python 3.14.0",
        source_title="Python Release Python 3.14.0",
    )
    # Genuine claim-specific factual sentence still passes cleanly
    assert is_quote_relevant_to_claim(
        "Python 3.14 includes an experimental just-in-time (JIT) compiler in official binaries.",
        "Experimental just-in-time (JIT) compiler binaries are included for Python 3.14.",
        source_title="Python Release Python 3.14.0",
    )


# ---------------------------------------------------------------------------
# Priority 3: Honest Per-Claim Evaluation Without Artificial Promotion
# ---------------------------------------------------------------------------


def test_single_corroboration_stays_partially_supported_and_two_promotes_naturally():
    """ConfidenceScorer/RetryRouter must not artificially promote single-source claims to supported/HIGH."""
    scorer = ConfidenceScorer()
    meta = {
        "SRC-001": {
            "source_id": "SRC-001",
            "domain": "docs.python.org",
            "is_independent": True,
            "published_date": "2025-10-07",
            "similarity_score": 0.90,
        },
        "SRC-002": {
            "source_id": "SRC-002",
            "domain": "python.org",
            "is_independent": True,
            "published_date": "2025-10-07",
            "similarity_score": 0.88,
        },
    }

    assert RetryRouter.compute_effective_status(1, 0) == "partially_supported"
    partial_res = scorer.score(
        claim={"claim_id": "CLM-001"},
        supporting_sources=["SRC-001"],
        contradicting_sources=[],
        source_metadata=meta,
        effective_status="partially_supported",
    )
    assert partial_res.score <= scorer.CAP_PARTIAL
    assert partial_res.label != "HIGH"

    # Once a second independent supporting source passes verification cleanly (no eval error),
    # status becomes 'supported' naturally through standard thresholding.
    assert RetryRouter.compute_effective_status(2, 0) == "supported"
    supported_res = scorer.score(
        claim={"claim_id": "CLM-001"},
        supporting_sources=["SRC-001", "SRC-002"],
        contradicting_sources=[],
        source_metadata=meta,
        effective_status="supported",
    )
    assert supported_res.score > scorer.CAP_PARTIAL
    assert supported_res.label == "HIGH"
