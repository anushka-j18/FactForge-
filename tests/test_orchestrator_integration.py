from __future__ import annotations

import copy
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from main import main as cli_main
from src.data.data_validator import ResearchDataValidator
from src.data.research_loader import ResearchDataLoader
from src.orchestration import (
    ClaimLifecycleState,
    ClaimStateMachine,
    ConfidenceScorer,
    ExhaustionReason,
    FactForgeOrchestrator,
    NullResearchProvider,
    OrchestrationRunResult,
    ReportSynthesizer,
    ResearchProviderInput,
    ResearchProviderOutput,
    RetryOutcome,
    RetryRouter,
    StaticFixtureResearchProvider,
    TransitionLogger,
)
from src.pipeline import FactForgePipeline


REF_DATE = date(2026, 12, 4)
SAMPLE_FILE = (
    Path(__file__).resolve().parents[1]
    / "test_data"
    / "sample_postgres_mongo.json"
)


class DeterministicFakeVerifier:
    """Fast deterministic ClaimVerifier stand-in requiring zero ML model loads."""

    def __init__(self, relation_map: Dict[tuple[str, str], Any]):
        self.relation_map = relation_map
        self.entailment_calls: List[tuple[str, str]] = []

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        ta = set(re.findall(r"[a-z0-9]+", a.lower()))
        tb = set(re.findall(r"[a-z0-9]+", b.lower()))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def filter_independent_sources(
        self, sources: List[Dict[str, Any]], threshold: float = 0.90
    ) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        for src in sources:
            txt = src.get("raw_text", "")
            if not any(self._jaccard(txt, prev.get("raw_text", "")) >= threshold for prev in kept):
                kept.append(src)
        return kept

    def check_entailment(self, claim: Dict[str, Any], source: Dict[str, Any]) -> str:
        key = (claim["claim_id"], source["source_id"])
        self.entailment_calls.append(key)
        res = self.relation_map.get(key, "unrelated")
        if isinstance(res, Exception):
            raise res
        return res

    @staticmethod
    def assign_verification_status(cross_check_results: Dict[str, Any]) -> str:
        sup = len(cross_check_results.get("supporting_sources", []))
        con = len(cross_check_results.get("contradicting_sources", []))
        if con > 0 and sup > 0:
            return "contradicted"
        if sup >= 2:
            return "supported"
        if sup == 1:
            return "partially_supported"
        return "unsupported"


def _build_base_dataset() -> Dict[str, Any]:
    return {
        "original_query": "Evaluate Postgres and MongoDB claims",
        "attempt_number": 1,
        "sub_questions": [
            {"sub_question_id": "SUB-1", "question_text": "PostgreSQL 16 vacuum?"},
            {"sub_question_id": "SUB-2", "question_text": "MongoDB latency?"},
            {"sub_question_id": "SUB-3", "question_text": "Unsupported claim?"},
        ],
        "sources": [
            {
                "source_id": "SRC-1",
                "url": "https://postgresql.org/docs/16",
                "domain": "postgresql.org",
                "title": "PG 16 Docs",
                "raw_text": "PostgreSQL 16 improves vacuum performance.",
                "published_date": "2026-06-01",
            },
            {
                "source_id": "SRC-2",
                "url": "https://ietf.org/pg-bench",
                "domain": "ietf.org",
                "title": "IETF PG Note",
                "raw_text": "Independent tests confirm PG 16 vacuum speedup.",
                "published_date": "2026-05-01",
            },
            {
                "source_id": "SRC-3",
                "url": "https://mongodb.com/docs/tx",
                "domain": "mongodb.com",
                "title": "Mongo Docs",
                "raw_text": "MongoDB transactions scale cleanly.",
                "published_date": "2026-04-01",
            },
            {
                "source_id": "SRC-4",
                "url": "https://vldb.org/mongo-bench",
                "domain": "vldb.org",
                "title": "VLDB Mongo Study",
                "raw_text": "Sharded MongoDB transactions show high latency penalties.",
                "published_date": "2026-03-01",
            },
        ],
        "extracted_claims": [
            {
                "claim_id": "CLM-SUP",
                "sub_question_id": "SUB-1",
                "source_id": "SRC-1",
                "claim_text": "PostgreSQL 16 improves vacuum performance.",
                "exact_quote": "PostgreSQL 16 improves vacuum performance.",
                "confidence_at_retrieval": 0.95,
            },
            {
                "claim_id": "CLM-CON",
                "sub_question_id": "SUB-2",
                "source_id": "SRC-3",
                "claim_text": "MongoDB transactions scale cleanly.",
                "exact_quote": "MongoDB transactions scale cleanly.",
                "confidence_at_retrieval": 0.90,
            },
            {
                "claim_id": "CLM-HAL",
                "sub_question_id": "SUB-3",
                "source_id": "SRC-4",
                "claim_text": "Sharded MongoDB never uses disk.",
                "exact_quote": "Sharded MongoDB transactions show high latency penalties.",
                "confidence_at_retrieval": 0.60,
            },
        ],
    }


def _make_orchestrator(
    verifier: DeterministicFakeVerifier,
    provider: Any = None,
    max_retries: int = 2,
    qwen_model: Any = None,
    use_mock_synth: bool = True,
) -> FactForgeOrchestrator:
    loader = ResearchDataLoader()
    validator = ResearchDataValidator()
    logger = TransitionLogger()
    sm = ClaimStateMachine(logger=logger, max_retries=max_retries)
    prov = provider if provider is not None else NullResearchProvider()
    router = RetryRouter(
        research_provider=prov,
        claim_verifier=verifier,  # type: ignore[arg-type]
        data_validator=validator,
        state_machine=sm,
        transition_logger=logger,
        max_retries=max_retries,
    )
    scorer = ConfidenceScorer()
    synth = ReportSynthesizer(qwen_model=qwen_model, use_mock=use_mock_synth)
    return FactForgeOrchestrator(
        data_loader=loader,
        data_validator=validator,
        claim_verifier=verifier,  # type: ignore[arg-type]
        state_machine=sm,
        transition_logger=logger,
        retry_router=router,
        confidence_scorer=scorer,
        report_synthesizer=synth,
        research_provider=prov,
        mode="mock",
    )


def test_complete_mock_orchestration_workflow_and_evidence_isolation():
    data = _build_base_dataset()
    provider = StaticFixtureResearchProvider(
        fixtures={
            ("CLM-HAL", 1): [
                {
                    "source_id": "SRC-RETRY-HAL1",
                    "url": "https://acm.org/hal-fix",
                    "domain": "acm.org",
                    "title": "ACM Paper",
                    "raw_text": "Sharded MongoDB stores index entries in memory only for ephemeral mode.",
                    "published_date": "2026-07-01",
                }
            ],
            ("CLM-CON", 1): [
                {
                    "source_id": "SRC-RETRY-CON1",
                    "url": "https://ieee.org/con-1",
                    "domain": "ieee.org",
                    "title": "IEEE Note",
                    "raw_text": "Another study on MongoDB sharded writes.",
                    "published_date": "2026-07-01",
                }
            ],
        }
    )
    verifier = DeterministicFakeVerifier(
        {
            ("CLM-SUP", "SRC-1"): "support",
            ("CLM-SUP", "SRC-2"): "support",
            ("CLM-CON", "SRC-3"): "support",
            ("CLM-CON", "SRC-4"): "contradict",
            ("CLM-CON", "SRC-RETRY-CON1"): "contradict",
            ("CLM-HAL", "SRC-RETRY-HAL1"): "support",
        }
    )
    orch = _make_orchestrator(verifier, provider=provider, max_retries=2)
    result = orch.run(data, reference_date=REF_DATE)

    assert isinstance(result, OrchestrationRunResult)
    assert result.status == "completed"
    assert result.summary["total_claims"] == 3
    assert result.summary["supported"] == 1
    assert result.summary["partially_supported"] == 1
    assert result.summary["contradicted"] == 1
    assert result.summary["resolved_on_retry"] == 1
    assert result.summary["pipeline_completed"] is True
    assert result.summary["all_claims_terminal"] is True
    assert result.summary["all_claims_resolved"] is False
    assert result.summary["has_unresolved_contradictions"] is True
    assert result.summary["has_exhausted_retries"] is True
    assert result.summary["resolution_status"] == "completed_with_unresolved"
    assert result.summary["verification_succeeded"] is False

    by_id = {c.claim_id: c for c in result.claims}

    # Supported claim took 0 retries
    assert by_id["CLM-SUP"].final_state == ClaimLifecycleState.VERIFIED_SUPPORTED
    assert by_id["CLM-SUP"].dispatched_retries == 0
    assert by_id["CLM-SUP"].confidence.label == "HIGH"

    # Hallucination resolved on retry 1 -> VERIFIED_PARTIAL; did NOT mutate CLM-SUP or CLM-CON
    assert by_id["CLM-HAL"].final_state == ClaimLifecycleState.VERIFIED_PARTIAL
    assert by_id["CLM-HAL"].dispatched_retries == 1
    assert by_id["CLM-HAL"].supporting_sources == ["SRC-RETRY-HAL1"]
    assert "SRC-RETRY-HAL1" not in by_id["CLM-SUP"].supporting_sources
    assert "SRC-RETRY-HAL1" not in by_id["CLM-CON"].supporting_sources
    assert "SRC-RETRY-CON1" not in by_id["CLM-HAL"].contradicting_sources

    # Contradicted claim exhausted after 2 retries and remains contradicted in unresolved queue & report
    assert by_id["CLM-CON"].final_state == ClaimLifecycleState.RETRY_EXHAUSTED
    assert by_id["CLM-CON"].dispatched_retries == 2
    assert by_id["CLM-CON"].confidence.label == "LOW"
    assert by_id["CLM-CON"].confidence.score <= 0.40
    assert len(result.unresolved_retry_queue) == 1
    assert result.unresolved_retry_queue[0]["claim_id"] == "CLM-CON"

    # Synthesized report & valid citations
    assert result.synthesized_report is not None
    assert result.synthesized_report.synthesis_mode == "mock"
    assert "SRC-RETRY-HAL1" in result.synthesized_report.cited_source_ids
    assert "SRC-4" in result.synthesized_report.cited_source_ids
    assert len(result.synthesized_report.unresolved_conflicts) == 1

    # No duplicate verification of previously evaluated sources
    assert len(verifier.entailment_calls) == len(set(verifier.entailment_calls))


def test_validation_failure_halts_before_verification_and_logs_transitions():
    bad_data = copy.deepcopy(_build_base_dataset())
    bad_data["extracted_claims"][0]["source_id"] = "SRC-MISSING"

    verifier = DeterministicFakeVerifier({})
    orch = _make_orchestrator(verifier)
    result = orch.run(bad_data, reference_date=REF_DATE)

    assert result.status == "validation_failed"
    assert result.validation["is_valid"] is False
    assert result.claims == []
    assert result.synthesized_report is None
    assert result.summary["pipeline_completed"] is False
    assert result.summary["all_claims_terminal"] is False
    assert result.summary["all_claims_resolved"] is False
    assert result.summary["has_unresolved_contradictions"] is False
    assert result.summary["has_exhausted_retries"] is False
    assert result.summary["resolution_status"] == "incomplete"
    assert result.summary["verification_succeeded"] is False
    assert verifier.entailment_calls == []
    assert all(
        r.to_state == ClaimLifecycleState.VALIDATION_FAILED
        for r in result.transition_log
        if r.from_state == ClaimLifecycleState.PENDING
    )


def test_claim_resolved_after_retry_2():
    data = _build_base_dataset()
    data["extracted_claims"] = [data["extracted_claims"][2]]  # only CLM-HAL
    data["sub_questions"] = [data["sub_questions"][2]]

    provider = StaticFixtureResearchProvider(
        fixtures={
            ("CLM-HAL", 1): [
                {
                    "source_id": "SRC-R1",
                    "url": "https://a.org/1",
                    "domain": "a.org",
                    "title": "A1",
                    "raw_text": "Attempt 1 unrelated context.",
                }
            ],
            ("CLM-HAL", 2): [
                {
                    "source_id": "SRC-R2A",
                    "url": "https://ieee.org/2a",
                    "domain": "ieee.org",
                    "title": "IEEE",
                    "raw_text": "Attempt 2 supporting evidence A.",
                    "published_date": "2026-06-01",
                },
                {
                    "source_id": "SRC-R2B",
                    "url": "https://acm.org/2b",
                    "domain": "acm.org",
                    "title": "ACM",
                    "raw_text": "Attempt 2 supporting evidence B.",
                    "published_date": "2026-06-01",
                },
            ],
        }
    )
    verifier = DeterministicFakeVerifier(
        {
            ("CLM-HAL", "SRC-R1"): "unrelated",
            ("CLM-HAL", "SRC-R2A"): "support",
            ("CLM-HAL", "SRC-R2B"): "support",
        }
    )
    orch = _make_orchestrator(verifier, provider=provider, max_retries=2)
    result = orch.run(data, reference_date=REF_DATE)

    c = result.claims[0]
    assert c.final_state == ClaimLifecycleState.VERIFIED_SUPPORTED
    assert c.effective_status == "supported"
    assert c.dispatched_retries == 2
    assert len(c.retry_history) == 2
    assert c.retry_history[0].resolved is False
    assert c.retry_history[1].resolved is True
    assert result.summary["resolved_on_retry"] == 1
    assert result.status == "completed"
    assert result.summary["pipeline_completed"] is True
    assert result.summary["all_claims_terminal"] is True
    assert result.summary["all_claims_resolved"] is True
    assert result.summary["has_unresolved_contradictions"] is False
    assert result.summary["has_exhausted_retries"] is False
    assert result.summary["resolution_status"] == "resolved"
    assert result.summary["verification_succeeded"] is True


def test_provider_exception_and_empty_source_outcomes_preserved():
    data = _build_base_dataset()
    data["extracted_claims"] = [data["extracted_claims"][2]]
    data["sub_questions"] = [data["sub_questions"][2]]

    class FlakyThenEmptyProvider:
        name = "flaky_provider"

        def fetch_tie_breaker(self, request: ResearchProviderInput) -> ResearchProviderOutput:
            if request.attempt_number == 1:
                raise TimeoutError("Timed out on attempt 1")
            return ResearchProviderOutput(sources=[], provider_name=self.name)

    verifier = DeterministicFakeVerifier({})
    orch = _make_orchestrator(verifier, provider=FlakyThenEmptyProvider(), max_retries=2)
    result = orch.run(data, reference_date=REF_DATE)

    c = result.claims[0]
    assert c.final_state == ClaimLifecycleState.RETRY_EXHAUSTED
    assert c.dispatched_retries == 2
    assert c.exhaustion_reason == ExhaustionReason.NO_USABLE_NEW_SOURCES
    assert c.retry_history[0].outcome == RetryOutcome.PROVIDER_ERROR
    assert "TimeoutError" in (c.retry_history[0].error or "")
    assert c.retry_history[1].outcome == RetryOutcome.NO_USABLE_NEW_SOURCES
    assert result.status == "completed"
    assert result.summary["pipeline_completed"] is True
    assert result.summary["all_claims_terminal"] is True
    assert result.summary["all_claims_resolved"] is False
    assert result.summary["has_unresolved_contradictions"] is False
    assert result.summary["has_exhausted_retries"] is True
    assert result.summary["resolution_status"] == "completed_with_unresolved"
    assert result.summary["verification_succeeded"] is False


def test_max_retries_0_1_and_2_configurations():
    for max_r in (0, 1, 2):
        data = _build_base_dataset()
        data["extracted_claims"] = [data["extracted_claims"][2]]
        data["sub_questions"] = [data["sub_questions"][2]]

        verifier = DeterministicFakeVerifier({})
        orch = _make_orchestrator(verifier, provider=NullResearchProvider(), max_retries=max_r)
        result = orch.run(data, reference_date=REF_DATE)

        c = result.claims[0]
        assert c.final_state == ClaimLifecycleState.RETRY_EXHAUSTED
        assert c.dispatched_retries == max_r
        assert len(c.retry_history) == max_r
        assert result.summary["total_dispatched_retries"] == max_r


def test_pure_contradiction_preserves_raw_and_effective_statuses():
    data = _build_base_dataset()
    data["extracted_claims"] = [data["extracted_claims"][1]]  # CLM-CON
    data["sub_questions"] = [data["sub_questions"][1]]

    # 0 supporting, 1 contradicting -> ClaimVerifier returns "unsupported", Track 3 effective_status = "contradicted"
    verifier = DeterministicFakeVerifier({("CLM-CON", "SRC-4"): "contradict"})
    orch = _make_orchestrator(verifier, provider=NullResearchProvider(), max_retries=1)
    result = orch.run(data, reference_date=REF_DATE)

    c = result.claims[0]
    assert c.verifier_raw_status == "unsupported"
    assert c.effective_status == "contradicted"
    assert c.confidence.label == "LOW"
    assert c.confidence.score <= 0.40


def test_qwen_synthesis_failure_falls_back_deterministically():
    data = _build_base_dataset()
    data["extracted_claims"] = [data["extracted_claims"][0]]
    data["sub_questions"] = [data["sub_questions"][0]]

    class BrokenQwen:
        def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            raise ValueError("Invalid JSON from Qwen")

    verifier = DeterministicFakeVerifier(
        {("CLM-SUP", "SRC-1"): "support", ("CLM-SUP", "SRC-2"): "support"}
    )
    orch = _make_orchestrator(
        verifier,
        qwen_model=BrokenQwen(),
        use_mock_synth=False,
    )
    result = orch.run(data, synthesize=True, reference_date=REF_DATE)

    assert result.synthesized_report is not None
    assert result.synthesized_report.synthesis_mode == "deterministic_fallback"
    assert any("deterministic fallback" in lim.lower() for lim in result.synthesized_report.limitations)


def test_synthesis_disabled_returns_none():
    data = _build_base_dataset()
    verifier = DeterministicFakeVerifier({("CLM-SUP", "SRC-1"): "support", ("CLM-SUP", "SRC-2"): "support"})
    orch = _make_orchestrator(verifier, max_retries=0)
    result = orch.run(data, synthesize=False, reference_date=REF_DATE)

    assert result.status == "completed"
    assert result.synthesized_report is None


def test_pipeline_run_orchestrated_and_backward_compatibility_with_run():
    pipeline = FactForgePipeline.from_config(use_mock=True)

    # Legacy run() output keys & structure unchanged
    legacy = pipeline.run(SAMPLE_FILE)
    assert set(legacy.keys()) == {
        "status",
        "mode",
        "original_query",
        "validation",
        "total_sources",
        "independent_sources_count",
        "independent_source_ids",
        "claims",
        "retry_queue",
        "summary",
    }
    assert legacy["summary"]["contradicted"] == 1

    # Opt-in run_orchestrated() with fixture provider resolves or tracks retries cleanly
    orchestrated = pipeline.run_orchestrated(
        SAMPLE_FILE,
        research_provider=NullResearchProvider(),
        max_retries=2,
        synthesize=True,
        reference_date=REF_DATE,
    )
    assert isinstance(orchestrated, OrchestrationRunResult)
    assert orchestrated.status == "completed"
    assert len(orchestrated.claims) == 3
    assert orchestrated.synthesized_report is not None
    assert orchestrated.summary["total_dispatched_retries"] == 2
    assert len(orchestrated.transition_log) >= 12


def test_cli_mock_orchestrate_json_and_flags(tmp_path, capsys):
    out_file = tmp_path / "orchestrated.json"
    report_dir = tmp_path / "cli_reports"
    exit_code = cli_main(
        [
            "--input",
            str(SAMPLE_FILE),
            "--output",
            str(out_file),
            "--mock",
            "--orchestrate",
            "--max-retries",
            "1",
            "--report-dir",
            str(report_dir),
            "--json",
        ]
    )

    assert exit_code == 0
    assert out_file.exists()

    printed = json.loads(capsys.readouterr().out)
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert printed == written
    assert written["status"] == "completed"
    assert written["synthesized_report"]["synthesis_mode"] == "mock"
    assert written["summary"]["total_dispatched_retries"] == 1
    assert len(written["transition_log"]) > 0

    # Test --no-synthesis and readable summary mode
    exit_code_text = cli_main(
        [
            "--input",
            str(SAMPLE_FILE),
            "--mock",
            "--orchestrate",
            "--max-retries",
            "0",
            "--no-synthesis",
            "--report-dir",
            str(report_dir),
        ]
    )
    assert exit_code_text == 0
    stdout_text = capsys.readouterr().out
    assert "FactForge Orchestrated Verification" in stdout_text
    assert "Execution & Resolution:" in stdout_text
    assert "pipeline_completed=True" in stdout_text
    assert "resolution_status=completed_with_unresolved" in stdout_text
    assert "verification_succeeded=False" in stdout_text
    assert "unresolved_contradictions=True" in stdout_text
    assert "exhausted_retries=True" in stdout_text
    assert "Executive Summary" not in stdout_text

    # Reject invalid --max-retries
    with pytest.raises(SystemExit):
        cli_main(["--mock", "--orchestrate", "--max-retries", "3"])


def test_terminal_supported_claim_with_evaluation_error_blocks_resolution():
    data = _build_base_dataset()
    data["extracted_claims"] = [data["extracted_claims"][0]]  # CLM-SUP in SUB-1
    data["sub_questions"] = [data["sub_questions"][0]]

    verifier = DeterministicFakeVerifier(
        {
            ("CLM-SUP", "SRC-1"): "support",
            ("CLM-SUP", "SRC-2"): "support",
            ("CLM-SUP", "SRC-3"): ValueError("Qwen did not return valid JSON"),
        }
    )
    orch = _make_orchestrator(verifier, max_retries=2)
    result = orch.run(data, reference_date=REF_DATE)

    assert result.status == "completed"
    assert result.claims[0].final_state == ClaimLifecycleState.VERIFIED_SUPPORTED
    assert result.summary["pipeline_completed"] is True
    assert result.summary["all_claims_terminal"] is True
    assert result.summary["all_claims_resolved"] is False
    assert result.summary["claims_with_evaluation_errors"] == 1
    assert result.summary["total_evaluation_errors"] == 1
    assert result.summary["unanswered_sub_questions"] == 0
    assert result.summary["resolution_status"] == "completed_with_unresolved"
    assert result.summary["verification_succeeded"] is False


def test_majority_failed_evaluations_with_single_support_is_not_verified_succeeded():
    # Regression matching live_test_run2 CLM-009/CLM-011: 5 failed evaluations + 1 support
    data = _build_base_dataset()
    data["extracted_claims"] = [data["extracted_claims"][0]]
    data["sub_questions"] = [data["sub_questions"][0]]
    data["sources"].extend(
        [
            {
                "source_id": "SRC-5",
                "url": "https://acm.org/db-5",
                "domain": "acm.org",
                "title": "ACM 5",
                "raw_text": "PostgreSQL storage page internals and WAL tuning details.",
                "published_date": "2026-06-01",
            },
            {
                "source_id": "SRC-6",
                "url": "https://ieee.org/db-6",
                "domain": "ieee.org",
                "title": "IEEE 6",
                "raw_text": "Distributed transaction coordinator benchmark methodology.",
                "published_date": "2026-06-01",
            },
        ]
    )

    verifier = DeterministicFakeVerifier(
        {
            ("CLM-SUP", "SRC-1"): "support",
            ("CLM-SUP", "SRC-2"): ValueError("Qwen did not return valid JSON"),
            ("CLM-SUP", "SRC-3"): ValueError("Qwen returned a quotation not found in source evidence."),
            ("CLM-SUP", "SRC-4"): ValueError("Qwen did not return valid JSON"),
            ("CLM-SUP", "SRC-5"): ValueError("Qwen returned a quotation not found in source evidence."),
            ("CLM-SUP", "SRC-6"): ValueError("Qwen did not return valid JSON"),
        }
    )
    orch = _make_orchestrator(verifier, max_retries=2)
    result = orch.run(data, reference_date=REF_DATE)

    assert result.status == "completed"
    assert result.claims[0].effective_status == "partially_supported"
    assert result.claims[0].final_state == ClaimLifecycleState.VERIFIED_PARTIAL
    assert result.summary["pipeline_completed"] is True
    assert result.summary["all_claims_terminal"] is True
    assert result.summary["all_claims_resolved"] is False
    assert result.summary["claims_with_evaluation_errors"] == 1
    assert result.summary["total_evaluation_errors"] == 5
    assert result.summary["resolution_status"] == "completed_with_unresolved"
    assert result.summary["verification_succeeded"] is False


def test_unanswered_sub_question_blocks_full_resolution_with_and_without_synthesis():
    data = _build_base_dataset()
    # Keep SUB-1 (covered by CLM-SUP) and SUB-2 (0 claims), omit SUB-2's claim
    data["extracted_claims"] = [data["extracted_claims"][0]]
    data["sub_questions"] = [data["sub_questions"][0], data["sub_questions"][1]]

    for synthesize_flag in (True, False):
        verifier = DeterministicFakeVerifier(
            {
                ("CLM-SUP", "SRC-1"): "support",
                ("CLM-SUP", "SRC-2"): "support",
            }
        )
        orch = _make_orchestrator(verifier, max_retries=0)
        result = orch.run(data, synthesize=synthesize_flag, reference_date=REF_DATE)

        assert result.status == "completed"
        assert result.summary["pipeline_completed"] is True
        assert result.summary["all_claims_terminal"] is True
        assert result.summary["all_claims_resolved"] is False
        assert result.summary["claims_with_evaluation_errors"] == 0
        assert result.summary["total_evaluation_errors"] == 0
        assert result.summary["unanswered_sub_questions"] == 1
        assert result.summary["resolution_status"] == "completed_with_unresolved"
        assert result.summary["verification_succeeded"] is False
        if synthesize_flag:
            assert result.synthesized_report is not None
            assert result.synthesized_report.sub_question_reports[1].overall_status == "no_claims"


def test_clean_supported_claims_and_full_subquestion_coverage_resolves():
    data = _build_base_dataset()
    data["extracted_claims"] = [data["extracted_claims"][0]]
    data["sub_questions"] = [data["sub_questions"][0]]

    verifier = DeterministicFakeVerifier(
        {
            ("CLM-SUP", "SRC-1"): "support",
            ("CLM-SUP", "SRC-2"): "support",
        }
    )
    orch = _make_orchestrator(verifier, max_retries=0)
    result = orch.run(data, reference_date=REF_DATE)

    assert result.status == "completed"
    assert result.summary["pipeline_completed"] is True
    assert result.summary["all_claims_terminal"] is True
    assert result.summary["all_claims_resolved"] is True
    assert result.summary["claims_with_evaluation_errors"] == 0
    assert result.summary["total_evaluation_errors"] == 0
    assert result.summary["unanswered_sub_questions"] == 0
    assert result.summary["resolution_status"] == "resolved"
    assert result.summary["verification_succeeded"] is True

