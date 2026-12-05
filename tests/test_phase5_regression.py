"""Offline regression tests for Phase 5 verification caching, chunked relevance, dedup, synthesis, and export."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import pytest

from main import main as cli_main
from src.data.data_validator import ResearchDataValidator
from src.data.research_loader import ResearchDataLoader
from src.orchestration import (
    ClaimStateMachine,
    ConfidenceScorer,
    FactForgeOrchestrator,
    NullResearchProvider,
    ReportExporter,
    ReportSynthesizer,
    RetryRouter,
    TransitionLogger,
)
from src.pipeline import FactForgePipeline
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.mock_searcher import OfflineFixtureSearcher
from src.research_agent.agent import ResearchAgent
from src.verification.claim_verifier import ClaimVerifier


def test_verifier_cache_includes_model_identity_and_never_caches_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.verification.claim_verifier.SourceIndependenceFilter", lambda _name: object())

    class _SeqQwen:
        def __init__(self, responses: List[Any], model_name: str = "qwen-a") -> None:
            self.responses = list(responses)
            self.model_name = model_name
            self.calls = 0

        def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            self.calls += 1
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    qwen_a = _SeqQwen(
        [
            ValueError("Transient malformed JSON"),
            {
                "verdict": "SUPPORTED",
                "reasoning": "Matches exact evidence quote.",
                "evidence_quote": "PostgreSQL uses MVCC",
            },
        ],
        model_name="qwen-a",
    )
    verifier = ClaimVerifier(qwen_a)
    claim = "PostgreSQL uses MVCC."
    evidence = "PostgreSQL uses MVCC for concurrent reads."

    # Error must NOT be cached: call 1 fails, call 2 retries and succeeds cleanly
    with pytest.raises(ValueError):
        verifier.verify(claim, evidence)
    res_ok = verifier.verify(claim, evidence)
    assert res_ok["verdict"] == "SUPPORTED"
    assert qwen_a.calls == 2

    # Subsequent identical call hits cache without extra model invocation
    detailed = verifier.evaluate_entailment({"claim_text": claim}, {"raw_text": evidence})
    assert detailed["relation"] == "support"
    assert detailed["evidence_quote"] == "PostgreSQL uses MVCC"
    assert detailed["reasoning"] == "Matches exact evidence quote."
    assert verifier.check_entailment({"claim_text": claim}, {"raw_text": evidence}) == "support"
    assert qwen_a.calls == 2
    assert verifier.cache_hits == 2

    # Switching verifier.qwen misses cache cleanly because model identity is in cache key
    qwen_b = _SeqQwen(
        [
            {
                "verdict": "CONTRADICTED",
                "reasoning": "New model contradicts claim.",
                "evidence_quote": "PostgreSQL uses MVCC",
            }
        ],
        model_name="qwen-b",
    )
    verifier.qwen = qwen_b
    res_b = verifier.evaluate_entailment({"claim_text": claim}, {"raw_text": evidence})
    assert res_b["relation"] == "contradict"
    assert qwen_b.calls == 1


def test_chunked_relevance_preserves_late_page_evidence() -> None:
    from src.verification.independence import SourceIndependenceFilter

    filt = SourceIndependenceFilter("all-MiniLM-L6-v2")
    filler = "Standard networking configuration options and HTTP timeouts apply to web services. " * 35  # > 2600 chars
    relevant_tail = (
        "PostgreSQL Serializable Snapshot Isolation prevents write skew anomalies during multi-row transactions."
    )
    sources = [
        {"source_id": "SRC-UNREL-1", "raw_text": "Gardening tips and soil pH balancing for tomatoes."},
        {"source_id": "SRC-UNREL-2", "raw_text": "Astronomy telescopes and lunar crater imaging filters."},
        {"source_id": "SRC-LATE", "raw_text": f"{filler}\n\n{relevant_tail}"},
    ]

    selected = filt.filter_relevant_sources_for_claim(
        "PostgreSQL Serializable Snapshot Isolation prevents write skew anomalies.",
        sources,
        max_sources=1,
        min_similarity=0.15,
    )
    assert [s["source_id"] for s in selected] == ["SRC-LATE"]

    # Pinned alternate origin IDs stay included even with max_sources=1
    pinned_selected = filt.filter_relevant_sources_for_claim(
        "PostgreSQL Serializable Snapshot Isolation prevents write skew anomalies.",
        sources,
        max_sources=1,
        min_similarity=0.15,
        origin_source_id="SRC-LATE",
        pinned_source_ids={"SRC-UNREL-2"},
    )
    assert {s["source_id"] for s in pinned_selected} == {"SRC-UNREL-2", "SRC-LATE"}


def test_synthesizer_rejects_hallucinated_subq_and_claim_ids() -> None:
    sources = [
        {"source_id": "SRC-1", "url": "https://postgresql.org", "domain": "postgresql.org", "title": "PG"},
    ]
    sub_qs = [{"sub_question_id": "SUB-001", "question_text": "How does PG ensure consistency?"}]
    conf = ConfidenceScorer().score(
        {"claim_id": "CLM-001", "claim_text": "PostgreSQL provides ACID.", "confidence_at_retrieval": 0.9},
        supporting_sources=["SRC-1"],
        source_metadata={"SRC-1": sources[0]},
        effective_status="supported",
        reference_date=date(2026, 12, 5),
    )
    from src.orchestration.schemas import ClaimLifecycleState, OrchestratedClaimResult

    claim = OrchestratedClaimResult(
        claim_id="CLM-001",
        sub_question_id="SUB-001",
        claim_text="PostgreSQL provides ACID.",
        origin_source_id="SRC-1",
        final_state=ClaimLifecycleState.VERIFIED_SUPPORTED,
        effective_status="supported",
        supporting_sources=["SRC-1"],
        confidence=conf,
    )

    class _BadSubqQwen:
        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024):
            return {
                "executive_summary": "SUB-005 and CLM-999 summarize findings.",
                "sub_question_reports": [
                    {
                        "sub_question_id": "SUB-001",
                        "summary": "Valid summary citing SRC-1.",
                        "cited_source_ids": ["SRC-1"],
                    }
                ],
                "cited_source_ids": ["SRC-1"],
                "unresolved_conflicts": [],
                "limitations": [],
            }

    report = ReportSynthesizer(qwen_model=_BadSubqQwen(), use_mock=False).synthesize(
        "PG consistency?",
        sub_qs,
        [claim],
        sources=sources,
    )
    assert report.synthesis_mode == "deterministic_fallback"
    assert "SUB-005" not in report.formatted_report
    assert "## Executive Summary" in report.formatted_report
    assert "## Unresolved Claims" in report.formatted_report
    assert "## Limitations" in report.formatted_report


def test_orchestrator_dedup_merges_origins_and_propagates_verified_evidence(tmp_path: Path) -> None:
    dataset = {
        "original_query": "Does PostgreSQL support ACID?",
        "sub_questions": [{"sub_question_id": "SUB-001", "question_text": "ACID support?"}],
        "sources": [
            {
                "source_id": "SRC-001",
                "url": "https://postgresql.org/acid",
                "domain": "postgresql.org",
                "title": "PG Docs",
                "raw_text": "PostgreSQL supports full ACID transactions across relational tables.",
                "published_date": "2026-01-01",
            },
            {
                "source_id": "SRC-002",
                "url": "https://acm.org/acid-study",
                "domain": "acm.org",
                "title": "ACM Study",
                "raw_text": "Independent benchmarks verify that PostgreSQL enforces strict ACID transactions under load.",
                "published_date": "2026-02-01",
            },
        ],
        "extracted_claims": [
            {
                "claim_id": "CLM-001",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-001",
                "claim_text": "PostgreSQL supports full ACID transactions.",
                "exact_quote": "PostgreSQL supports full ACID transactions",
                "confidence_at_retrieval": 0.95,
            },
            {
                "claim_id": "CLM-002",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-002",
                "claim_text": "PostgreSQL supports full ACID transactions!",  # duplicate norm text, alt source
                "exact_quote": "PostgreSQL enforces strict ACID transactions",
                "confidence_at_retrieval": 0.90,
            },
        ],
    }

    class _QuoteFakeVerifier:
        def filter_independent_sources(self, sources, threshold=0.90):
            return list(sources)

        def filter_relevant_sources(self, claim, sources, max_sources=4, min_similarity=0.18):
            return list(sources)

        def evaluate_entailment(self, claim, source):
            if source["source_id"] == "SRC-001":
                return {
                    "relation": "support",
                    "verdict": "SUPPORTED",
                    "evidence_quote": "PostgreSQL supports full ACID transactions across relational tables.",
                    "reasoning": "Confirmed verbatim by PG Docs.",
                }
            return {
                "relation": "support",
                "verdict": "SUPPORTED",
                "evidence_quote": "PostgreSQL enforces strict ACID transactions under load.",
                "reasoning": "Confirmed independently by ACM Study.",
            }

        def assign_verification_status(self, cross_check):
            return "supported" if len(cross_check["supporting_sources"]) >= 2 else "partially_supported"

    logger = TransitionLogger()
    sm = ClaimStateMachine(logger=logger, max_retries=0)
    validator = ResearchDataValidator()
    verifier = _QuoteFakeVerifier()
    rr = RetryRouter(
        research_provider=NullResearchProvider(),
        claim_verifier=verifier,  # type: ignore[arg-type]
        data_validator=validator,
        state_machine=sm,
        transition_logger=logger,
        max_retries=0,
    )
    orch = FactForgeOrchestrator(
        data_loader=ResearchDataLoader(),
        data_validator=validator,
        claim_verifier=verifier,  # type: ignore[arg-type]
        state_machine=sm,
        transition_logger=logger,
        retry_router=rr,
        confidence_scorer=ConfidenceScorer(),
        report_synthesizer=ReportSynthesizer(use_mock=True),
        max_sources_per_claim=1,
    )

    result = orch.run(dataset, reference_date=date(2026, 12, 5))
    assert result.summary["deduplicated_claims_count"] == 1
    assert len(result.claims) == 1
    clm = result.claims[0]
    assert clm.alternate_origin_source_ids == ["SRC-002"]
    assert set(clm.supporting_sources) == {"SRC-001", "SRC-002"}
    assert len(clm.verified_evidence) == 2
    assert any("enforces strict ACID transactions" in ev.evidence_quote for ev in clm.verified_evidence)

    # Export twice into tmp_path -> unique folders + Markdown + JSON + PDF
    info_1 = ReportExporter.export(result, report_dir=tmp_path)
    info_2 = ReportExporter.export(result, report_dir=tmp_path)
    assert info_1["run_id"] != info_2["run_id"]
    assert Path(info_1["markdown_path"]).exists()
    assert Path(info_1["json_path"]).exists()
    assert info_1["pdf_path"] and Path(info_1["pdf_path"]).exists()

    md_text = Path(info_1["markdown_path"]).read_text(encoding="utf-8")
    assert "Extracted Claim Quote" in md_text
    assert "Verified Supporting Evidence (ClaimVerifier):" in md_text
    assert "Confirmed independently by ACM Study." in md_text


def test_cli_exports_diagnostic_report_to_tmp_dir_on_empty_retrieval(tmp_path: Path) -> None:
    report_dir = tmp_path / "diag_reports"
    exit_code = cli_main(
        [
            "--query",
            "obscure nonexistent topic xyzzy987",
            "--mock",
            "--report-dir",
            str(report_dir),
            "--json",
        ]
    )
    assert exit_code == 1
    created_runs = [p for p in report_dir.iterdir() if p.is_dir()]
    assert len(created_runs) == 1
    assert (created_runs[0] / "report.md").exists()
    assert (created_runs[0] / "report.json").exists()
