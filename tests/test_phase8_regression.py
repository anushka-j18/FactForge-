"""Offline regression tests for Phase 8 claim dedup, evidence quality, JSON parsing, synthesis consistency, and timings."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.data.data_validator import ResearchDataValidator
from src.data.research_loader import ResearchDataLoader
from src.data.text_normalization import (
    are_claims_semantically_equivalent,
    canonicalize_dates,
    is_quote_relevant_to_claim,
    is_substantive_quote,
)
from src.models.qwen_model import QwenModel
from src.orchestration import (
    ClaimLifecycleState,
    ClaimStateMachine,
    ConfidenceScorer,
    FactForgeOrchestrator,
    NullResearchProvider,
    OrchestratedClaimResult,
    ReportExporter,
    ReportSynthesizer,
    RetryRouter,
    TransitionLogger,
)
from src.pipeline import FactForgePipeline
from src.research_agent.agent import ResearchAgent
from src.research_agent.claim_extractor import ClaimExtractor
from src.research_agent.llm.base import BaseLLMClient
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.mock_searcher import OfflineFixtureSearcher
from src.research_agent.schemas import Source
from src.verification.claim_verifier import ClaimVerifier


class _StubFilter:
    """Lightweight offline stub avoiding HuggingFace/SentenceTransformer instantiation."""

    model_name = "stub-minilm"

    def filter_independent_sources(self, sources: List[Dict[str, Any]], threshold: float = 0.90) -> List[Dict[str, Any]]:
        return list(sources)

    def filter_relevant_sources_for_claim(
        self,
        claim_text: str,
        sources_with_passages: List[Dict[str, Any]],
        *,
        max_sources: int | None = 4,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        return list(sources_with_passages[:max_sources] if max_sources else sources_with_passages)


def test_date_canonicalization_and_semantic_claim_dedup_guards() -> None:
    assert canonicalize_dates("PostgreSQL 16 was released on September 14, 2023.") == (
        "PostgreSQL 16 was released on 2023-09-14."
    )
    assert canonicalize_dates("PostgreSQL 16 was released on 14 Sep 2023.") == (
        "PostgreSQL 16 was released on 2023-09-14."
    )

    c1 = "PostgreSQL 16 was released on September 14, 2023."
    c2 = "The release date of PostgreSQL 16 is 2023-09-14."
    c3 = "PostgreSQL 16 was released on 14 Sep 2023."
    assert are_claims_semantically_equivalent(c1, c2) is True
    assert are_claims_semantically_equivalent(c1, c3) is True

    # Distinct facts, versions, dates, negations, and qualifiers must NOT merge
    assert are_claims_semantically_equivalent(
        c1, "PostgreSQL 16 reaches end of life on November 9, 2028."
    ) is False
    assert are_claims_semantically_equivalent(
        c1, "PostgreSQL 16.1 was released on September 14, 2023."
    ) is False
    assert are_claims_semantically_equivalent(
        c1, "PostgreSQL 16 was released on September 14, 2023 only for Linux."
    ) is False
    assert are_claims_semantically_equivalent(
        "PostgreSQL supports MVCC.",
        "PostgreSQL does not support MVCC.",
    ) is False
    assert are_claims_semantically_equivalent(
        "MongoDB transactions scale without latency degradation.",
        "Sharded MongoDB transactions scale without latency degradation.",
    ) is False


def test_orchestrator_merges_paraphrased_date_claims_and_preserves_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.verification.claim_verifier.SourceIndependenceFilter", lambda _name: _StubFilter())

    dataset = {
        "original_query": "What is the release date of PostgreSQL 16?",
        "sub_questions": [{"sub_question_id": "SUB-001", "question_text": "What is the release date of PostgreSQL 16?"}],
        "sources": [
            {
                "source_id": "SRC-001",
                "url": "https://www.postgresql.org/about/news/postgresql-16-released-2715/",
                "domain": "postgresql.org",
                "title": "PostgreSQL 16 Released!",
                "raw_text": "September 14, 2023 - PostgreSQL Global Development Group released PostgreSQL 16.",
                "published_date": "2023-09-14",
            },
            {
                "source_id": "SRC-002",
                "url": "https://www.postgresql.org/docs/release/16.0/",
                "domain": "postgresql.org",
                "title": "Release Notes",
                "raw_text": "Release date: 2023-09-14\nMajor enhancements in PostgreSQL 16.",
                "published_date": "2023-09-14",
            },
            {
                "source_id": "SRC-003",
                "url": "https://tecadmin.net/software/postgresql/16/",
                "domain": "tecadmin.net",
                "title": "PostgreSQL 16 Support Status",
                "raw_text": "On this page\nPostgreSQL 16 was released on 14 Sep 2023. Supported until 9 Nov 2028.",
                "published_date": "2026-11-20",
            },
        ],
        "extracted_claims": [
            {
                "claim_id": "CLM-001",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-001",
                "claim_text": "PostgreSQL 16 was released on September 14, 2023.",
                "exact_quote": "September 14, 2023 - PostgreSQL Global Development Group released PostgreSQL 16.",
                "confidence_at_retrieval": 0.95,
            },
            {
                "claim_id": "CLM-002",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-002",
                "claim_text": "The release date of PostgreSQL 16 is 2023-09-14.",
                "exact_quote": "Release date: 2023-09-14",
                "confidence_at_retrieval": 0.95,
            },
            {
                "claim_id": "CLM-003",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-003",
                "claim_text": "PostgreSQL 16 was released on 14 Sep 2023.",
                "exact_quote": "PostgreSQL 16 was released on 14 Sep 2023.",
                "confidence_at_retrieval": 0.95,
            },
        ],
    }

    class _ExactQuoteQwen:
        model_name = "mock-verifier"

        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 240) -> Dict[str, Any]:
            if "release date: 2023-09-14" in user_prompt.lower():
                quote = "Release date: 2023-09-14"
            elif "14 sep 2023" in user_prompt.lower():
                quote = "PostgreSQL 16 was released on 14 Sep 2023."
            else:
                quote = "September 14, 2023 - PostgreSQL Global Development Group released PostgreSQL 16."
            return {
                "verdict": "SUPPORTED",
                "reasoning": "Source confirms release date.",
                "evidence_quote": quote,
            }

    verifier = ClaimVerifier(_ExactQuoteQwen())
    logger = TransitionLogger()
    sm = ClaimStateMachine(logger=logger, max_retries=0)
    validator = ResearchDataValidator()
    orch = FactForgeOrchestrator(
        data_loader=ResearchDataLoader(),
        data_validator=validator,
        claim_verifier=verifier,
        state_machine=sm,
        transition_logger=logger,
        retry_router=RetryRouter(
            research_provider=NullResearchProvider(),
            claim_verifier=verifier,
            data_validator=validator,
            state_machine=sm,
            transition_logger=logger,
            max_retries=0,
        ),
        confidence_scorer=ConfidenceScorer(),
        report_synthesizer=ReportSynthesizer(use_mock=True),
    )

    result = orch.run(dataset, reference_date=date(2026, 12, 5))
    assert result.summary["total_claims_before_dedup"] == 3
    assert result.summary["deduplicated_claims_count"] == 2
    assert result.summary["total_claims"] == 1
    assert len(result.claims) == 1
    assert result.claims[0].origin_source_id == "SRC-001"
    assert result.claims[0].alternate_origin_source_ids == ["SRC-002", "SRC-003"]
    assert result.claims[0].effective_status == "supported"
    assert set(result.claims[0].supporting_sources) == {"SRC-001", "SRC-002", "SRC-003"}
    assert "stage_timings_seconds" in result.summary
    assert set(result.summary["stage_timings_seconds"]).issuperset(
        {
            "validation_and_filtering_seconds",
            "verification_and_retries_seconds",
            "synthesis_seconds",
            "orchestration_total_seconds",
        }
    )


def test_claim_verifier_rejects_navigation_and_unrelated_quotes_without_fabrication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.verification.claim_verifier.SourceIndependenceFilter", lambda _name: _StubFilter())

    evidence_text = (
        "On this page\n"
        "Table of contents\n"
        "PostgreSQL 16 was released on 14 Sep 2023.\n"
        "Related articles\n"
    )

    class _NavQuoteQwen:
        def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            return {
                "verdict": "SUPPORTED",
                "reasoning": "Confirmed.",
                "evidence_quote": "On this page\n",
            }

    verifier_nav = ClaimVerifier(_NavQuoteQwen())
    with pytest.raises(ValueError, match="non-substantive or navigation"):
        verifier_nav.verify("PostgreSQL 16 was released on September 14, 2023.", evidence_text)
    assert verifier_nav.cache_misses == 1
    assert len(verifier_nav._verification_cache) == 0

    class _UnrelatedQuoteQwen:
        def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            return {
                "verdict": "SUPPORTED",
                "reasoning": "Confirmed.",
                "evidence_quote": "Python 3.12 introduced type parameter syntax.",
            }

    verifier_unrel = ClaimVerifier(_UnrelatedQuoteQwen())
    with pytest.raises(ValueError, match="unrelated to the claim"):
        verifier_unrel.verify(
            "PostgreSQL 16 was released on September 14, 2023.",
            "On this page\nPython 3.12 introduced type parameter syntax.\nPostgreSQL 16 exists.",
        )

    assert is_substantive_quote("On this page\n") is False
    assert is_substantive_quote("Release date: 2023-09-14") is True
    assert is_quote_relevant_to_claim(
        "PostgreSQL 16 was released on September 14, 2023.",
        "Release date: 2023-09-14",
    ) is True


def test_claim_verifier_uses_focused_window_and_240_token_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.verification.claim_verifier.SourceIndependenceFilter", lambda _name: _StubFilter())

    class _BudgetCaptureQwen:
        def __init__(self) -> None:
            self.prompts: List[str] = []
            self.budgets: List[Any] = []

        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int | None = None) -> Dict[str, Any]:
            self.prompts.append(user_prompt)
            self.budgets.append(max_new_tokens)
            return {
                "verdict": "SUPPORTED",
                "reasoning": "Release date verified verbatim.",
                "evidence_quote": "Release date: 2023-09-14",
            }

    qwen = _BudgetCaptureQwen()
    verifier = ClaimVerifier(qwen)
    long_filler = ("General database documentation line describing indexing and vacuum flags.\n" * 80)
    full_evidence = f"On this page\n{long_filler}\nRelease date: 2023-09-14\n{long_filler}"

    res = verifier.verify("PostgreSQL 16 was released on September 14, 2023.", full_evidence)
    assert res["verdict"] == "SUPPORTED"
    assert res["evidence_quote"] == "Release date: 2023-09-14"
    assert qwen.budgets == [240]
    assert len(qwen.prompts[0]) < len(full_evidence)


def test_claim_extractor_trims_navigation_header_and_discards_boilerplate() -> None:
    class _StubLLM(BaseLLMClient):
        def generate_json(self, prompt: str, system_prompt: str = "") -> Dict[str, Any]:
            return {
                "claims": [
                    {
                        "claim": "PostgreSQL 16 was released on 14 Sep 2023.",
                        "quote": "On this page\nPostgreSQL 16 was released on 14 Sep 2023.",
                    },
                    {
                        "claim": "Table of contents lists PostgreSQL 16 sections.",
                        "quote": "On this page",
                    },
                ]
            }

        def generate_text(self, prompt: str, system_prompt: str = "") -> str:
            return "{}"

        def is_available(self) -> bool:
            return True

    src = Source(
        source_id="SRC-001",
        url="https://example.org/pg16",
        domain="example.org",
        title="PG16",
        raw_text="On this page\nPostgreSQL 16 was released on 14 Sep 2023. Supported until 9 Nov 2028.",
    )
    extractor = ClaimExtractor(llm_client=_StubLLM())
    claims = extractor.extract(src, "What is the release date of PostgreSQL 16?", "SUB-001")
    assert len(claims) == 1
    assert claims[0].exact_quote == "PostgreSQL 16 was released on 14 Sep 2023."


def test_qwen_model_json_sanitizer_handles_newlines_trailing_commas_but_rejects_truncation() -> None:
    class _DummyHFModel:
        def eval(self) -> None:
            return None

    class _DummyTokenizer:
        eos_token_id = 0

    qwen = QwenModel(model=_DummyHFModel(), tokenizer=_DummyTokenizer())

    # Complete root object with raw newline inside quote + trailing comma + prose fence parses cleanly
    noisy_complete = (
        "Here is the verification JSON:\n"
        "```json\n"
        '{\n'
        '  "verdict": "SUPPORTED",\n'
        '  "reasoning": "Line 1\nLine 2",\n'
        '  "evidence_quote": "PostgreSQL 16 released on September 14, 2023.",\n'
        '}\n'
        "```\n"
        "Done."
    )
    qwen.generate_text = lambda system_prompt, user_prompt, max_new_tokens=None: noisy_complete  # type: ignore[method-assign]
    parsed = qwen.generate_json("sys", "user")
    assert parsed["verdict"] == "SUPPORTED"
    assert parsed["reasoning"] == "Line 1\nLine 2"

    # Truncated object must still raise ValueError (never silently repaired)
    truncated = '{"verdict": "SUPPORTED", "reasoning": "Ok", "evidence_quote": "PostgreSQL'
    qwen.generate_text = lambda system_prompt, user_prompt, max_new_tokens=None: truncated  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="valid JSON"):
        qwen.generate_json("sys", "user")


def test_synthesizer_rejects_hallucinated_contradictions_when_contradicted_zero(tmp_path: Path) -> None:
    sources = [
        {"source_id": "SRC-1", "url": "https://postgresql.org", "domain": "postgresql.org", "title": "PG 16"},
    ]
    sub_qs = [{"sub_question_id": "SUB-001", "question_text": "What is the release date of PostgreSQL 16?"}]
    conf = ConfidenceScorer().score(
        {"claim_id": "CLM-001", "claim_text": "PostgreSQL 16 was released on September 14, 2023.", "confidence_at_retrieval": 0.95},
        supporting_sources=["SRC-1"],
        source_metadata={"SRC-1": sources[0]},
        effective_status="partially_supported",
        reference_date=date(2026, 12, 5),
    )
    claim = OrchestratedClaimResult(
        claim_id="CLM-001",
        sub_question_id="SUB-001",
        claim_text="PostgreSQL 16 was released on September 14, 2023.",
        origin_source_id="SRC-1",
        final_state=ClaimLifecycleState.VERIFIED_PARTIAL,
        effective_status="partially_supported",
        supporting_sources=["SRC-1"],
        confidence=conf,
        evaluation_errors=[{"source_id": "SRC-2", "attempt_number": 0, "error": "Malformed JSON"}],
    )

    class _ContradictionHallucinatingQwen:
        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            return {
                "executive_summary": "Verifying PostgreSQL 16 release date based on supported, partially supported, and contradictory information.",
                "sub_question_reports": [
                    {
                        "sub_question_id": "SUB-001",
                        "summary": "PostgreSQL 16 was released on September 14, 2023 (SRC-1).",
                        "supporting_source_ids": ["SRC-1"],
                        "contradicting_source_ids": [],
                        "cited_source_ids": ["SRC-1"],
                    }
                ],
                "unresolved_conflicts": ["No contradictions found between supported and contradictory information"],
                "cited_source_ids": ["SRC-1"],
                "limitations": ["Conflicting information exists between supported and contradictory sources."],
            }

    report = ReportSynthesizer(qwen_model=_ContradictionHallucinatingQwen(), use_mock=False).synthesize(
        "What is the release date of PostgreSQL 16?",
        sub_qs,
        [claim],
        sources=sources,
    )
    assert report.synthesis_mode == "deterministic_fallback"
    assert report.unresolved_conflicts == []
    assert not any("Conflicting information" in lim for lim in report.limitations)
    assert "## Final Conclusion" not in report.formatted_report  # exporter renders Section 13

    from src.orchestration.schemas import OrchestrationRunResult

    orch_result = OrchestrationRunResult(
        status="completed",
        mode="qwen",
        original_query="What is the release date of PostgreSQL 16?",
        validation={"is_valid": True, "errors": [], "warnings": [], "summary": {}},
        total_sources=1,
        independent_sources_count=1,
        independent_source_ids=["SRC-1"],
        claims=[claim],
        synthesized_report=report,
        summary={
            "total_claims": 1,
            "supported": 0,
            "partially_supported": 1,
            "contradicted": 0,
            "unsupported": 0,
            "failed": 0,
            "claims_with_evaluation_errors": 1,
            "total_evaluation_errors": 1,
            "retry_exhausted": 0,
            "unanswered_sub_questions": 0,
            "pipeline_completed": True,
            "all_claims_terminal": True,
            "all_claims_resolved": False,
            "resolution_status": "completed_with_unresolved",
            "verification_succeeded": False,
            "overall_confidence": conf.score,
            "overall_confidence_label": conf.label,
            "stage_timings_seconds": {"total_seconds": 1.25},
        },
    )
    exported = ReportExporter.export(orch_result, report_dir=tmp_path, generate_pdf=False)
    md = Path(exported["markdown_path"]).read_text(encoding="utf-8")
    assert "unsupported/contradicted/failed" not in md
    assert "1 claim(s) recorded 1 source evaluation error(s)" in md
    assert "Stage Timings" in md


def test_pipeline_run_from_query_records_research_and_end_to_end_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.verification.claim_verifier.SourceIndependenceFilter", lambda _name: _StubFilter())

    pipeline = FactForgePipeline.from_config(use_mock=True)
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=OfflineFixtureSearcher(),
        max_claims_per_subquestion=3,
    )
    res = pipeline.run_from_query(
        "Compare PostgreSQL and MongoDB features",
        research_agent=agent,
        use_mock=True,
        max_retries=0,
    )
    timings = res.summary.get("stage_timings_seconds", {})
    assert "research_seconds" in timings
    assert "verification_and_retries_seconds" in timings
    assert "end_to_end_total_seconds" in timings
    assert timings["end_to_end_total_seconds"] >= timings["research_seconds"]
