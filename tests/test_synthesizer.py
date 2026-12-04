from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

import pytest

from src.orchestration import (
    ClaimLifecycleState,
    ConfidenceScorer,
    ExhaustionReason,
    OrchestratedClaimResult,
    ReportSynthesizer,
    SynthesizedReport,
)


REF_DATE = date(2026, 12, 4)


def _make_sources() -> List[Dict[str, Any]]:
    return [
        {
            "source_id": "SRC-1",
            "url": "https://postgresql.org/docs/16",
            "domain": "postgresql.org",
            "title": "PostgreSQL 16 Docs",
            "raw_text": "PostgreSQL 16 improves vacuum performance.",
            "published_date": "2026-06-01",
        },
        {
            "source_id": "SRC-2",
            "url": "https://ietf.org/pg-study",
            "domain": "ietf.org",
            "title": "Database Concurrency Note",
            "raw_text": "PostgreSQL 16 reduces index bloat during concurrent writes.",
            "published_date": "2026-05-01",
        },
        {
            "source_id": "SRC-3",
            "url": "https://mongodb.com/docs/tx",
            "domain": "mongodb.com",
            "title": "MongoDB Transactions",
            "raw_text": "MongoDB transactions scale without latency degradation.",
            "published_date": "2026-04-01",
        },
        {
            "source_id": "SRC-4",
            "url": "https://vldb.org/bench",
            "domain": "vldb.org",
            "title": "VLDB Distributed Benchmark",
            "raw_text": "Sharded MongoDB transactions incur latency penalties.",
            "published_date": "2026-03-01",
        },
        {
            "source_id": "SRC-UNREL",
            "url": "https://redis.io/docs",
            "domain": "redis.io",
            "title": "Redis Cache",
            "raw_text": "Redis stores keys in memory.",
            "published_date": "2026-02-01",
        },
    ]


def _make_sub_questions() -> List[Dict[str, Any]]:
    return [
        {"sub_question_id": "SUB-1", "question_text": "How does PostgreSQL 16 perform?"},
        {"sub_question_id": "SUB-2", "question_text": "How do MongoDB transactions scale?"},
        {"sub_question_id": "SUB-3", "question_text": "Are there unverified claims?"},
    ]


def _make_claims(sources: List[Dict[str, Any]]) -> List[OrchestratedClaimResult]:
    scorer = ConfidenceScorer()
    src_map = {s["source_id"]: s for s in sources}

    c1_data = {
        "claim_id": "CLM-1",
        "sub_question_id": "SUB-1",
        "source_id": "SRC-1",
        "claim_text": "PostgreSQL 16 improves vacuum performance.",
        "confidence_at_retrieval": 0.95,
    }
    c1_conf = scorer.score(
        c1_data,
        supporting_sources=["SRC-1", "SRC-2"],
        source_metadata=src_map,
        effective_status="supported",
        reference_date=REF_DATE,
    )

    c2_data = {
        "claim_id": "CLM-2",
        "sub_question_id": "SUB-2",
        "source_id": "SRC-3",
        "claim_text": "MongoDB transactions scale without latency degradation.",
        "confidence_at_retrieval": 0.90,
    }
    c2_conf = scorer.score(
        c2_data,
        supporting_sources=["SRC-3"],
        contradicting_sources=["SRC-4"],
        source_metadata=src_map,
        dispatched_retries=2,
        effective_status="contradicted",
        reference_date=REF_DATE,
    )

    c3_data = {
        "claim_id": "CLM-3",
        "sub_question_id": "SUB-3",
        "source_id": "SRC-UNREL",
        "claim_text": "Redis invented ACID SQL transactions in 1990.",
        "confidence_at_retrieval": 0.60,
    }
    c3_conf = scorer.score(
        c3_data,
        supporting_sources=[],
        contradicting_sources=[],
        unrelated_sources=["SRC-UNREL"],
        source_metadata=src_map,
        dispatched_retries=2,
        effective_status="unsupported",
        reference_date=REF_DATE,
    )

    return [
        OrchestratedClaimResult(
            claim_id="CLM-1",
            sub_question_id="SUB-1",
            claim_text=c1_data["claim_text"],
            origin_source_id="SRC-1",
            final_state=ClaimLifecycleState.VERIFIED_SUPPORTED,
            effective_status="supported",
            verifier_raw_status="supported",
            supporting_sources=["SRC-1", "SRC-2"],
            confidence=c1_conf,
        ),
        OrchestratedClaimResult(
            claim_id="CLM-2",
            sub_question_id="SUB-2",
            claim_text=c2_data["claim_text"],
            origin_source_id="SRC-3",
            final_state=ClaimLifecycleState.RETRY_EXHAUSTED,
            effective_status="contradicted",
            verifier_raw_status="contradicted",
            exhaustion_reason=ExhaustionReason.UNRESOLVED_AFTER_NEW_EVIDENCE,
            supporting_sources=["SRC-3"],
            contradicting_sources=["SRC-4"],
            dispatched_retries=2,
            confidence=c2_conf,
        ),
        OrchestratedClaimResult(
            claim_id="CLM-3",
            sub_question_id="SUB-3",
            claim_text=c3_data["claim_text"],
            origin_source_id="SRC-UNREL",
            final_state=ClaimLifecycleState.RETRY_EXHAUSTED,
            effective_status="unsupported",
            verifier_raw_status="unsupported",
            exhaustion_reason=ExhaustionReason.NO_USABLE_NEW_SOURCES,
            unrelated_sources=["SRC-UNREL"],
            dispatched_retries=2,
            confidence=c3_conf,
        ),
    ]


class FakeQwenSynth:
    def __init__(self, response: Any = None, exc: Exception | None = None):
        self.response = response
        self.exc = exc
        self.prompts: List[Dict[str, str]] = []

    def generate_json(self, system_prompt: str, user_prompt: str) -> Any:
        self.prompts.append({"system": system_prompt, "user": user_prompt})
        if self.exc is not None:
            raise self.exc
        return self.response


def _valid_qwen_payload() -> Dict[str, Any]:
    return {
        "executive_summary": (
            "CLM-1 is supported across SRC-1 and SRC-2. "
            "CLM-2 remains contradicted between SRC-3 and SRC-4. "
            "CLM-3 is unsupported."
        ),
        "sub_question_reports": [
            {
                "sub_question_id": "SUB-1",
                "summary": "PostgreSQL 16 vacuum improvement is supported by SRC-1 and SRC-2.",
                "supporting_source_ids": ["SRC-1", "SRC-2"],
                "contradicting_source_ids": [],
                "cited_source_ids": ["SRC-1", "SRC-2"],
            },
            {
                "sub_question_id": "SUB-2",
                "summary": "SRC-3 supports scaling without degradation, while SRC-4 contradicts it.",
                "supporting_source_ids": ["SRC-3"],
                "contradicting_source_ids": ["SRC-4"],
                "cited_source_ids": ["SRC-3", "SRC-4"],
            },
            {
                "sub_question_id": "SUB-3",
                "summary": "Claim CLM-3 remains unsupported with no corroborating sources.",
                "supporting_source_ids": [],
                "contradicting_source_ids": [],
                "cited_source_ids": [],
            },
        ],
        "unresolved_conflicts": ["CLM-2 conflicts between SRC-3 and SRC-4."],
        "cited_source_ids": ["SRC-1", "SRC-2", "SRC-3", "SRC-4"],
        "limitations": ["Heuristic confidence scores are not truth probabilities."],
    }


def test_deterministic_mock_synthesis():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    synth = ReportSynthesizer(use_mock=True)
    report = synth.synthesize("Compare Postgres and Mongo", sub_qs, claims, sources=sources)

    assert isinstance(report, SynthesizedReport)
    assert report.synthesis_mode == "mock"
    assert report.cited_source_ids == ["SRC-1", "SRC-2", "SRC-3", "SRC-4"]
    assert "SRC-UNREL" not in report.cited_source_ids
    assert len(report.unresolved_conflicts) == 1
    assert "CLM-2" in report.unresolved_conflicts[0]
    assert report.sub_question_reports[2].overall_status == "unsupported"
    assert any("mock synthesis" in lim.lower() for lim in report.limitations)


def test_real_mode_synthesis_with_valid_mocked_qwen_json():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    fake_qwen = FakeQwenSynth(response=_valid_qwen_payload())
    synth = ReportSynthesizer(qwen_model=fake_qwen, use_mock=False)
    report = synth.synthesize("Compare Postgres and Mongo", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "qwen"
    assert len(fake_qwen.prompts) == 1
    assert report.sub_question_reports[0].overall_status == "supported"
    assert report.sub_question_reports[1].overall_status == "contradicted"
    assert report.sub_question_reports[2].overall_status == "unsupported"
    assert report.cited_source_ids == ["SRC-1", "SRC-2", "SRC-3", "SRC-4"]
    expected_avg = round(sum(c.confidence.score for c in claims) / len(claims), 4)
    assert report.overall_confidence == expected_avg


def test_malformed_json_triggers_deterministic_fallback():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    fake_qwen = FakeQwenSynth(exc=ValueError("Qwen did not return valid JSON"))
    synth = ReportSynthesizer(qwen_model=fake_qwen, use_mock=False)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "deterministic_fallback"
    assert any("deterministic fallback" in lim.lower() for lim in report.limitations)
    assert "SRC-UNREL" not in report.cited_source_ids


def test_invalid_pydantic_output_triggers_fallback():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    bad_payload = _valid_qwen_payload()
    bad_payload["executive_summary"] = ""  # invalid empty summary
    fake_qwen = FakeQwenSynth(response=bad_payload)
    synth = ReportSynthesizer(qwen_model=fake_qwen, use_mock=False)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "deterministic_fallback"
    assert any("executive_summary" in lim for lim in report.limitations)


def test_hallucinated_source_id_rejected_and_falls_back():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    bad_payload = _valid_qwen_payload()
    bad_payload["cited_source_ids"].append("SRC-HALLUCINATED-999")
    fake_qwen = FakeQwenSynth(response=bad_payload)
    synth = ReportSynthesizer(qwen_model=fake_qwen, use_mock=False)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "deterministic_fallback"
    assert "SRC-HALLUCINATED-999" not in report.cited_source_ids


def test_citation_associated_with_wrong_claim_or_unrelated_source_rejected():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    # Case A: SUB-1 cites SRC-3 (which belongs to SUB-2, not SUB-1)
    wrong_claim_payload = _valid_qwen_payload()
    wrong_claim_payload["sub_question_reports"][0]["cited_source_ids"] = ["SRC-1", "SRC-3"]
    synth_wrong = ReportSynthesizer(qwen_model=FakeQwenSynth(response=wrong_claim_payload), use_mock=False)
    report_wrong = synth_wrong.synthesize("Query", sub_qs, claims, sources=sources)
    assert report_wrong.synthesis_mode == "deterministic_fallback"
    assert "SRC-3" not in report_wrong.sub_question_reports[0].cited_source_ids

    # Case B: SUB-3 cites unrelated source SRC-UNREL
    unrel_payload = _valid_qwen_payload()
    unrel_payload["sub_question_reports"][2]["cited_source_ids"] = ["SRC-UNREL"]
    synth_unrel = ReportSynthesizer(qwen_model=FakeQwenSynth(response=unrel_payload), use_mock=False)
    report_unrel = synth_unrel.synthesize("Query", sub_qs, claims, sources=sources)
    assert report_unrel.synthesis_mode == "deterministic_fallback"
    assert "SRC-UNREL" not in report_unrel.sub_question_reports[2].cited_source_ids


def test_supporting_and_contradicting_citations_must_remain_distinguishable():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    # Model tries to misclassify contradicting SRC-4 as supporting in SUB-2
    swapped_payload = _valid_qwen_payload()
    swapped_payload["sub_question_reports"][1]["supporting_source_ids"] = ["SRC-3", "SRC-4"]
    swapped_payload["sub_question_reports"][1]["contradicting_source_ids"] = []

    synth = ReportSynthesizer(qwen_model=FakeQwenSynth(response=swapped_payload), use_mock=False)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "deterministic_fallback"
    assert "supporting=['SRC-3'], contradicting=['SRC-4']" in report.sub_question_reports[1].summary


def test_unsupported_claims_cannot_be_upgraded_to_supported():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    upgraded_payload = _valid_qwen_payload()
    upgraded_payload["sub_question_reports"][2]["overall_status"] = "supported"

    synth = ReportSynthesizer(qwen_model=FakeQwenSynth(response=upgraded_payload), use_mock=False)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "deterministic_fallback"
    assert report.sub_question_reports[2].overall_status == "unsupported"


def test_unresolved_conflicts_preserved_and_cannot_be_hidden():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    hidden_conflict_payload = _valid_qwen_payload()
    hidden_conflict_payload["unresolved_conflicts"] = []

    synth = ReportSynthesizer(qwen_model=FakeQwenSynth(response=hidden_conflict_payload), use_mock=False)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "deterministic_fallback"
    assert len(report.unresolved_conflicts) == 1
    assert "CLM-2" in report.unresolved_conflicts[0]


def test_confidence_scores_preserved_accurately():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    synth = ReportSynthesizer(use_mock=True)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    expected_overall = round(sum(c.confidence.score for c in claims) / 3, 4)
    assert report.overall_confidence == expected_overall
    assert report.sub_question_reports[0].average_confidence == claims[0].confidence.score
    assert report.sub_question_reports[1].average_confidence == claims[1].confidence.score
    assert report.sub_question_reports[2].average_confidence == claims[2].confidence.score


def test_missing_sub_question_claims_handled_cleanly():
    sources = _make_sources()
    sub_qs = _make_sub_questions() + [
        {"sub_question_id": "SUB-EMPTY", "question_text": "What about pricing?"}
    ]
    claims = _make_claims(sources)

    synth = ReportSynthesizer(use_mock=True)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    empty_sq = [sq for sq in report.sub_question_reports if sq.sub_question_id == "SUB-EMPTY"][0]
    assert empty_sq.overall_status == "no_claims"
    assert empty_sq.claim_ids == []
    assert empty_sq.average_confidence == 0.0
    assert empty_sq.cited_source_ids == []


def test_model_execution_exception_triggers_fallback():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    synth = ReportSynthesizer(
        qwen_model=FakeQwenSynth(exc=RuntimeError("CUDA OOM")),
        use_mock=False,
    )
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "deterministic_fallback"
    assert any("CUDA OOM" in lim for lim in report.limitations)


def test_repeated_fallback_calls_are_deterministic():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    synth = ReportSynthesizer(
        qwen_model=FakeQwenSynth(exc=ValueError("Bad JSON")),
        use_mock=False,
    )
    first = synth.synthesize("Query", sub_qs, claims, sources=sources)
    second = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert first.model_dump() == second.model_dump()


def test_synthesis_passes_1024_max_new_tokens_when_supported():
    from src.models.qwen_model import QwenModel

    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    class BudgetAwareQwen:
        def __init__(self) -> None:
            self.calls: List[Dict[str, Any]] = []

        def generate_json(
            self,
            system_prompt: str,
            user_prompt: str,
            max_new_tokens: int | None = None,
        ) -> Dict[str, Any]:
            self.calls.append(
                {
                    "system": system_prompt,
                    "user": user_prompt,
                    "max_new_tokens": max_new_tokens,
                }
            )
            return _valid_qwen_payload()

    budget_qwen = BudgetAwareQwen()
    synth = ReportSynthesizer(qwen_model=budget_qwen, use_mock=False)
    report = synth.synthesize("Query", sub_qs, claims, sources=sources)

    assert report.synthesis_mode == "qwen"
    assert len(budget_qwen.calls) == 1
    assert budget_qwen.calls[0]["max_new_tokens"] == 1024

    class KwargsQwen:
        def __init__(self) -> None:
            self.kwargs_seen: List[Dict[str, Any]] = []

        def generate_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> Dict[str, Any]:
            self.kwargs_seen.append(kwargs)
            return _valid_qwen_payload()

    kwargs_qwen = KwargsQwen()
    synth_kwargs = ReportSynthesizer(qwen_model=kwargs_qwen, use_mock=False)
    synth_kwargs.synthesize("Query", sub_qs, claims, sources=sources)
    assert kwargs_qwen.kwargs_seen == [{"max_new_tokens": 1024}]

    # Verify real QwenModel receives 1024 during synthesis while its default remains 512.
    class _DummyModel:
        def eval(self) -> None:
            return None

    class _DummyTok:
        eos_token_id = 0

    real_shape_qwen = QwenModel(model=_DummyModel(), tokenizer=_DummyTok())
    assert real_shape_qwen.max_new_tokens == 512

    seen_budgets: List[Any] = []
    import json as _json

    def fake_generate_text(system_prompt: str, user_prompt: str, max_new_tokens: Any = None) -> str:
        seen_budgets.append(max_new_tokens)
        return _json.dumps(_valid_qwen_payload())

    real_shape_qwen.generate_text = fake_generate_text  # type: ignore[method-assign]
    ReportSynthesizer(qwen_model=real_shape_qwen, use_mock=False).synthesize(
        "Query", sub_qs, claims, sources=sources
    )
    real_shape_qwen.generate_json("sys", "user")

    assert seen_budgets == [1024, None]
    assert real_shape_qwen.max_new_tokens == 512


def test_internal_type_error_is_not_retried_and_triggers_fallback():
    sources = _make_sources()
    sub_qs = _make_sub_questions()
    claims = _make_claims(sources)

    class BuggyBudgetQwen:
        def __init__(self) -> None:
            self.call_count = 0

        def generate_json(
            self,
            system_prompt: str,
            user_prompt: str,
            max_new_tokens: int | None = None,
        ) -> Dict[str, Any]:
            self.call_count += 1
            raise TypeError("internal generation TypeError")

    buggy = BuggyBudgetQwen()
    report = ReportSynthesizer(qwen_model=buggy, use_mock=False).synthesize(
        "Query", sub_qs, claims, sources=sources
    )

    assert buggy.call_count == 1
    assert report.synthesis_mode == "deterministic_fallback"
    assert any("internal generation TypeError" in lim for lim in report.limitations)
