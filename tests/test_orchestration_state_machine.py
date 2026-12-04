from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.data.data_validator import ResearchDataValidator
from src.orchestration import (
    ClaimLifecycleState,
    ClaimStateMachine,
    ConfidenceBreakdown,
    ConfidenceScore,
    ExhaustionReason,
    InvalidStateTransitionError,
    OrchestratedClaimResult,
    OrchestrationRunResult,
    ResearchProviderInput,
    ResearchProviderOutput,
    ResearchSourcePayload,
    RetryOutcome,
    RetryReason,
    RetryRequest,
    RetryResult,
    StateTransitionRecord,
    SubQuestionReport,
    SynthesizedReport,
    TransitionLogger,
)


def _reach_verifying(sm: ClaimStateMachine, claim_id: str) -> None:
    sm.initialize(claim_id)
    sm.transition(claim_id, ClaimLifecycleState.VALIDATED, "Input validated")
    sm.transition(claim_id, ClaimLifecycleState.VERIFYING, "Verification started")


def test_schema_constraints_and_validator_compatibility():
    assert ResearchDataValidator.SOURCE_FIELDS.issubset(
        set(ResearchSourcePayload.model_fields.keys())
    )

    valid_source = ResearchSourcePayload(
        source_id="SRC-001",
        url="https://www.postgresql.org/docs/16/",
        domain="postgresql.org",
        title="PostgreSQL Docs",
        raw_text="PostgreSQL 16 improves vacuum performance.",
        published_date="2023-09-14",
    )
    assert valid_source.source_id == "SRC-001"

    with pytest.raises(ValidationError):
        ResearchSourcePayload(
            source_id="   ",
            url="https://example.com",
            domain="example.com",
            title="Empty ID",
            raw_text="Valid text",
        )

    with pytest.raises(ValidationError):
        RetryRequest(
            claim_id="CLM-1",
            sub_question_id="SUB-1",
            reason=RetryReason.CONTRADICTION,
            attempt_number=3,
        )

    with pytest.raises(ValidationError):
        ResearchProviderInput(
            original_query="Test query",
            claim_id="CLM-1",
            claim_text="Claim",
            sub_question_id="SUB-1",
            reason=RetryReason.HALLUCINATION,
            attempt_number=0,
        )

    with pytest.raises(ValidationError):
        ConfidenceScore(
            claim_id="CLM-1",
            score=1.05,
            label="HIGH",
            breakdown=ConfidenceBreakdown(
                source_agreement=1.0,
                independent_diversity=1.0,
                source_authority_heuristic=0.9,
                recency=0.8,
                retrieval_signal=0.9,
                insufficient_evidence_ratio=0.0,
                raw_weighted_score=0.95,
                final_score=0.95,
                measured_weight_fraction=1.0,
                fallback_weight_fraction=0.0,
                confidence_basis="measured",
            ),
        )

    naive_dt = datetime(2026, 12, 4, 12, 0, 0)
    with pytest.raises(ValidationError):
        StateTransitionRecord(
            claim_id="CLM-1",
            from_state=None,
            to_state=ClaimLifecycleState.PENDING,
            reason="Naive datetime should fail",
            timestamp=naive_dt,
        )

    offset_dt = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    rec = StateTransitionRecord(
        claim_id="CLM-1",
        from_state=None,
        to_state=ClaimLifecycleState.PENDING,
        reason="Aware datetime normalized to UTC",
        timestamp=offset_dt,
    )
    assert rec.timestamp.tzinfo == timezone.utc
    assert rec.timestamp.hour == 6 and rec.timestamp.minute == 30


def test_state_machine_retry_bounds_configuration():
    with pytest.raises(ValueError):
        ClaimStateMachine(max_retries=-1)
    with pytest.raises(ValueError):
        ClaimStateMachine(max_retries=3)

    sm_zero = ClaimStateMachine(max_retries=0)
    _reach_verifying(sm_zero, "CLM-0")
    sm_zero.transition("CLM-0", ClaimLifecycleState.HALLUCINATION_DETECTED, "No support")
    with pytest.raises(InvalidStateTransitionError):
        sm_zero.transition("CLM-0", ClaimLifecycleState.RETRY_QUEUED, "Cannot queue when max=0")
    sm_zero.transition("CLM-0", ClaimLifecycleState.RETRY_EXHAUSTED, "Zero retries allowed")
    assert sm_zero.is_terminal("CLM-0")
    assert sm_zero.get_dispatched_retries("CLM-0") == 0


def test_happy_paths_supported_partial_and_validation_failed():
    sm = ClaimStateMachine()

    # Supported path
    _reach_verifying(sm, "CLM-SUP")
    sm.transition("CLM-SUP", ClaimLifecycleState.VERIFIED_SUPPORTED, "2+ independent sources agree")
    assert sm.get_state("CLM-SUP") == ClaimLifecycleState.VERIFIED_SUPPORTED
    assert sm.is_terminal("CLM-SUP")
    assert not sm.can_retry("CLM-SUP")

    # Partially supported path
    _reach_verifying(sm, "CLM-PART")
    sm.transition("CLM-PART", ClaimLifecycleState.VERIFIED_PARTIAL, "1 independent source supports")
    assert sm.get_state("CLM-PART") == ClaimLifecycleState.VERIFIED_PARTIAL
    assert sm.is_terminal("CLM-PART")

    # Validation failed path
    sm.initialize("CLM-INV")
    sm.transition("CLM-INV", ClaimLifecycleState.VALIDATION_FAILED, "Missing source reference")
    assert sm.get_state("CLM-INV") == ClaimLifecycleState.VALIDATION_FAILED
    assert sm.is_terminal("CLM-INV")


def test_fatal_failure_transitions_from_verifying_and_reverifying():
    sm = ClaimStateMachine()

    _reach_verifying(sm, "CLM-FAIL-1")
    sm.transition("CLM-FAIL-1", ClaimLifecycleState.FAILED, "Unhandled runtime exception")
    assert sm.is_terminal("CLM-FAIL-1")

    _reach_verifying(sm, "CLM-FAIL-2")
    sm.transition("CLM-FAIL-2", ClaimLifecycleState.CONTRADICTION_DETECTED, "Conflict found")
    sm.transition("CLM-FAIL-2", ClaimLifecycleState.RETRY_QUEUED, "Queue retry 1")
    sm.transition("CLM-FAIL-2", ClaimLifecycleState.RETRIEVING, "Dispatch retry 1")
    sm.transition("CLM-FAIL-2", ClaimLifecycleState.REVERIFYING, "New source fetched")
    sm.transition("CLM-FAIL-2", ClaimLifecycleState.FAILED, "Fatal verification crash")
    assert sm.is_terminal("CLM-FAIL-2")
    assert sm.get_dispatched_retries("CLM-FAIL-2") == 1


def test_contradiction_retry_success_and_hallucination_retry_exhaustion():
    sm = ClaimStateMachine()

    # Contradiction resolved on retry 1 -> VERIFIED_SUPPORTED
    _reach_verifying(sm, "CLM-RES")
    sm.transition("CLM-RES", ClaimLifecycleState.CONTRADICTION_DETECTED, "Support vs contradict")
    assert sm.can_retry("CLM-RES")
    sm.transition("CLM-RES", ClaimLifecycleState.RETRY_QUEUED, "Queue tie-breaker")
    rec1 = sm.transition("CLM-RES", ClaimLifecycleState.RETRIEVING, "Dispatch tie-breaker 1")
    assert rec1.attempt_number == 1
    assert sm.get_dispatched_retries("CLM-RES") == 1
    sm.transition("CLM-RES", ClaimLifecycleState.REVERIFYING, "Evaluating tie-breaker")
    sm.transition("CLM-RES", ClaimLifecycleState.VERIFIED_SUPPORTED, "Resolved after tie-breaker")
    assert sm.is_terminal("CLM-RES")

    # Hallucination unresolved across 2 retries -> RETRY_EXHAUSTED
    _reach_verifying(sm, "CLM-EXH")
    sm.transition("CLM-EXH", ClaimLifecycleState.HALLUCINATION_DETECTED, "Unsupported")

    # Cannot jump to RETRY_EXHAUSTED before 2 dispatched retries
    with pytest.raises(InvalidStateTransitionError):
        sm.transition("CLM-EXH", ClaimLifecycleState.RETRY_EXHAUSTED, "Too early")

    # Attempt 1
    sm.transition("CLM-EXH", ClaimLifecycleState.RETRY_QUEUED, "Queue retry 1")
    r1 = sm.transition("CLM-EXH", ClaimLifecycleState.RETRIEVING, "Dispatch retry 1")
    assert r1.attempt_number == 1
    sm.transition("CLM-EXH", ClaimLifecycleState.REVERIFYING, "Verify new source 1")
    sm.transition("CLM-EXH", ClaimLifecycleState.HALLUCINATION_DETECTED, "Still unsupported")

    # Attempt 2
    sm.transition("CLM-EXH", ClaimLifecycleState.RETRY_QUEUED, "Queue retry 2")
    r2 = sm.transition("CLM-EXH", ClaimLifecycleState.RETRIEVING, "Dispatch retry 2")
    assert r2.attempt_number == 2
    sm.transition("CLM-EXH", ClaimLifecycleState.REVERIFYING, "Verify new source 2")
    sm.transition("CLM-EXH", ClaimLifecycleState.CONTRADICTION_DETECTED, "New source contradicted")

    # Attempt 3 must be rejected; must transition to RETRY_EXHAUSTED
    assert not sm.can_retry("CLM-EXH")
    with pytest.raises(InvalidStateTransitionError):
        sm.transition("CLM-EXH", ClaimLifecycleState.RETRY_QUEUED, "Cannot exceed 2 retries")

    exhausted = sm.transition(
        "CLM-EXH",
        ClaimLifecycleState.RETRY_EXHAUSTED,
        "Max retries (2) reached while unresolved",
        metadata={"exhaustion_reason": ExhaustionReason.UNRESOLVED_AFTER_NEW_EVIDENCE.value},
    )
    assert exhausted.attempt_number == 2
    assert sm.is_terminal("CLM-EXH")


def test_provider_failure_and_no_new_sources_retry_paths():
    sm = ClaimStateMachine()

    # Attempt 1: provider failure -> Attempt 2: no usable new sources -> RETRY_EXHAUSTED
    _reach_verifying(sm, "CLM-PROV")
    sm.transition("CLM-PROV", ClaimLifecycleState.HALLUCINATION_DETECTED, "Unsupported initially")
    sm.transition("CLM-PROV", ClaimLifecycleState.RETRY_QUEUED, "Queue attempt 1")
    sm.transition("CLM-PROV", ClaimLifecycleState.RETRIEVING, "Dispatch attempt 1")
    sm.transition(
        "CLM-PROV",
        ClaimLifecycleState.RETRY_PROVIDER_FAILED,
        "Provider timeout",
        metadata={"error": "TimeoutError"},
    )
    assert sm.get_dispatched_retries("CLM-PROV") == 1
    assert sm.can_retry("CLM-PROV")

    sm.transition("CLM-PROV", ClaimLifecycleState.RETRY_QUEUED, "Queue attempt 2")
    sm.transition("CLM-PROV", ClaimLifecycleState.RETRIEVING, "Dispatch attempt 2")
    sm.transition(
        "CLM-PROV",
        ClaimLifecycleState.RETRY_NO_NEW_SOURCES,
        "Provider returned only duplicate URLs",
    )
    assert sm.get_dispatched_retries("CLM-PROV") == 2
    assert not sm.can_retry("CLM-PROV")

    with pytest.raises(InvalidStateTransitionError):
        sm.transition("CLM-PROV", ClaimLifecycleState.RETRY_QUEUED, "Cannot dispatch attempt 3")

    sm.transition(
        "CLM-PROV",
        ClaimLifecycleState.RETRY_EXHAUSTED,
        "No usable new sources after 2 dispatched retries",
        metadata={"exhaustion_reason": ExhaustionReason.NO_USABLE_NEW_SOURCES.value},
    )
    assert sm.is_terminal("CLM-PROV")

    # Separate claim ending directly from RETRY_PROVIDER_FAILED at attempt 2
    _reach_verifying(sm, "CLM-PROV-ERR")
    sm.transition("CLM-PROV-ERR", ClaimLifecycleState.CONTRADICTION_DETECTED, "Conflict")
    sm.transition("CLM-PROV-ERR", ClaimLifecycleState.RETRY_QUEUED, "Queue 1")
    sm.transition("CLM-PROV-ERR", ClaimLifecycleState.RETRIEVING, "Dispatch 1")
    sm.transition("CLM-PROV-ERR", ClaimLifecycleState.RETRY_NO_NEW_SOURCES, "Empty result")
    sm.transition("CLM-PROV-ERR", ClaimLifecycleState.RETRY_QUEUED, "Queue 2")
    sm.transition("CLM-PROV-ERR", ClaimLifecycleState.RETRIEVING, "Dispatch 2")
    sm.transition("CLM-PROV-ERR", ClaimLifecycleState.RETRY_PROVIDER_FAILED, "503 error")
    sm.transition(
        "CLM-PROV-ERR",
        ClaimLifecycleState.RETRY_EXHAUSTED,
        "Provider error on second retry",
        metadata={"exhaustion_reason": ExhaustionReason.PROVIDER_ERROR.value},
    )
    assert sm.is_terminal("CLM-PROV-ERR")

    # Partial resolution after retry 1 via REVERIFYING -> VERIFIED_PARTIAL
    _reach_verifying(sm, "CLM-PART-RETRY")
    sm.transition("CLM-PART-RETRY", ClaimLifecycleState.HALLUCINATION_DETECTED, "Unsupported")
    sm.transition("CLM-PART-RETRY", ClaimLifecycleState.RETRY_QUEUED, "Queue 1")
    sm.transition("CLM-PART-RETRY", ClaimLifecycleState.RETRIEVING, "Dispatch 1")
    sm.transition("CLM-PART-RETRY", ClaimLifecycleState.REVERIFYING, "1 new source retrieved")
    sm.transition("CLM-PART-RETRY", ClaimLifecycleState.VERIFIED_PARTIAL, "Single source supports")
    assert sm.is_terminal("CLM-PART-RETRY")


def test_illegal_transitions_and_terminal_state_enforcement():
    sm = ClaimStateMachine()

    with pytest.raises(InvalidStateTransitionError):
        sm.transition("CLM-X", ClaimLifecycleState.VALIDATED, "Must initialize as PENDING first")

    sm.initialize("CLM-X")
    with pytest.raises(InvalidStateTransitionError):
        sm.initialize("CLM-X")

    with pytest.raises(InvalidStateTransitionError):
        sm.transition("CLM-X", ClaimLifecycleState.VERIFYING, "Cannot skip VALIDATED")

    sm.transition("CLM-X", ClaimLifecycleState.VALIDATED, "Validated")
    sm.transition("CLM-X", ClaimLifecycleState.VERIFYING, "Verifying")
    sm.transition("CLM-X", ClaimLifecycleState.VERIFIED_SUPPORTED, "Supported")

    for target in ClaimLifecycleState:
        with pytest.raises(InvalidStateTransitionError):
            sm.transition("CLM-X", target, f"Cannot leave terminal state to {target.value}")


def test_transition_logger_append_only_ordering_and_immutability():
    logger = TransitionLogger()
    sm = ClaimStateMachine(logger=logger)

    meta = {"source_ids": ["SRC-001"]}
    sm.initialize("CLM-1", metadata=meta)
    meta["source_ids"].append("TAMPERED")

    sm.transition("CLM-1", ClaimLifecycleState.VALIDATED, "Valid")
    sm.initialize("CLM-2")

    all_history = logger.get_history()
    assert len(all_history) == 3
    assert [r.claim_id for r in all_history] == ["CLM-1", "CLM-1", "CLM-2"]
    assert all_history[0].from_state is None
    assert all_history[0].to_state == ClaimLifecycleState.PENDING
    assert all_history[0].metadata == {"source_ids": ["SRC-001"]}
    assert all(r.timestamp.tzinfo == timezone.utc for r in all_history)

    clm1_history = sm.get_history("CLM-1")
    assert len(clm1_history) == 2
    assert clm1_history[1].from_state == ClaimLifecycleState.PENDING
    assert clm1_history[1].to_state == ClaimLifecycleState.VALIDATED

    # Mutating returned list does not affect internal append-only store
    all_history.clear()
    assert logger.count() == 3
    assert logger.count("CLM-1") == 2


def test_downstream_report_schemas_validate_cleanly():
    breakdown = ConfidenceBreakdown(
        source_agreement=0.70,
        independent_diversity=0.85,
        source_authority_heuristic=0.80,
        recency=0.80,
        retrieval_signal=0.95,
        insufficient_evidence_ratio=0.0,
        raw_weighted_score=0.785,
        final_score=0.785,
        measured_weight_fraction=1.0,
        fallback_weight_fraction=0.0,
        confidence_basis="measured",
    )
    score = ConfidenceScore(claim_id="CLM-1", score=0.785, label="HIGH", breakdown=breakdown)
    claim_res = OrchestratedClaimResult(
        claim_id="CLM-1",
        sub_question_id="SUB-1",
        claim_text="PostgreSQL 16 improves vacuum performance.",
        origin_source_id="SRC-001",
        final_state=ClaimLifecycleState.VERIFIED_SUPPORTED,
        effective_status="supported",
        verifier_raw_status="supported",
        supporting_sources=["SRC-001", "SRC-004"],
        confidence=score,
    )
    sub_report = SubQuestionReport(
        sub_question_id="SUB-1",
        question_text="How does PostgreSQL 16 perform?",
        claim_ids=["CLM-1"],
        summary="PostgreSQL 16 improves vacuum performance.",
        overall_status="supported",
        average_confidence=0.785,
        cited_source_ids=["SRC-001", "SRC-004"],
    )
    synth = SynthesizedReport(
        original_query="PostgreSQL 16 performance",
        executive_summary="Supported across two independent sources.",
        overall_confidence=0.785,
        overall_confidence_label="HIGH",
        sub_question_reports=[sub_report],
        cited_source_ids=["SRC-001", "SRC-004"],
        synthesis_mode="mock",
    )
    run_res = OrchestrationRunResult(
        status="completed",
        mode="mock",
        original_query="PostgreSQL 16 performance",
        validation={"is_valid": True, "errors": [], "warnings": [], "summary": {}},
        total_sources=2,
        independent_sources_count=2,
        independent_source_ids=["SRC-001", "SRC-004"],
        claims=[claim_res],
        synthesized_report=synth,
        summary={"total_claims": 1},
    )
    assert run_res.claims[0].verifier_raw_status == "supported"
    assert run_res.synthesized_report.overall_confidence_label == "HIGH"
