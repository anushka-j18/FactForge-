from __future__ import annotations

import re
from typing import Any, Dict, List

import pytest

from src.data.data_validator import ResearchDataValidator
from src.orchestration import (
    ClaimLifecycleState,
    ClaimStateMachine,
    ExhaustionReason,
    NullResearchProvider,
    ResearchProviderInput,
    ResearchProviderOutput,
    RetryNotEligibleError,
    RetryOutcome,
    RetryReason,
    RetryRouter,
    StaticFixtureResearchProvider,
    TransitionLogger,
)


def _make_source(
    source_id: str,
    url: str,
    raw_text: str,
    domain: str = "example.org",
    title: str = "Source Title",
) -> Dict[str, Any]:
    return {
        "source_id": source_id,
        "url": url,
        "domain": domain,
        "title": title,
        "raw_text": raw_text,
    }


def _make_claim(claim_id: str = "CLM-001", text: str = "Claim text") -> Dict[str, Any]:
    return {
        "claim_id": claim_id,
        "sub_question_id": "SUB-001",
        "source_id": "SRC-001",
        "claim_text": text,
        "exact_quote": text,
    }


class FakeClaimVerifier:
    """Deterministic test double matching ClaimVerifier's public methods without loading ML weights."""

    def __init__(self, relation_by_source_id: Dict[str, Any]):
        self.relation_by_source_id = relation_by_source_id
        self.checked_calls: List[Dict[str, Any]] = []
        self.filter_calls: List[Dict[str, Any]] = []

    @staticmethod
    def _token_jaccard(text_a: str, text_b: str) -> float:
        toks_a = set(re.findall(r"[a-z0-9]+", text_a.lower()))
        toks_b = set(re.findall(r"[a-z0-9]+", text_b.lower()))
        if not toks_a or not toks_b:
            return 0.0
        return len(toks_a & toks_b) / len(toks_a | toks_b)

    def filter_independent_sources(
        self, sources: List[Dict[str, Any]], threshold: float = 0.90
    ) -> List[Dict[str, Any]]:
        self.filter_calls.append({"count": len(sources), "threshold": threshold})
        kept: List[Dict[str, Any]] = []
        for src in sources:
            text = src.get("raw_text", "")
            if not any(
                self._token_jaccard(text, prev.get("raw_text", "")) >= threshold
                for prev in kept
            ):
                kept.append(src)
        return kept

    def check_entailment(self, claim: Dict[str, Any], source: Dict[str, Any]) -> str:
        sid = source["source_id"]
        self.checked_calls.append(
            {"claim_id": claim["claim_id"], "claim_text": claim["claim_text"], "source_id": sid}
        )
        outcome = self.relation_by_source_id.get(sid, "unrelated")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _setup_router(
    provider: Any,
    verifier: FakeClaimVerifier,
    similarity_threshold: float = 0.90,
) -> tuple[RetryRouter, ClaimStateMachine, TransitionLogger]:
    logger = TransitionLogger()
    sm = ClaimStateMachine(logger=logger)
    router = RetryRouter(
        research_provider=provider,
        claim_verifier=verifier,  # type: ignore[arg-type]
        data_validator=ResearchDataValidator(),
        state_machine=sm,
        transition_logger=logger,
        similarity_threshold=similarity_threshold,
    )
    return router, sm, logger


def _init_claim_at(
    sm: ClaimStateMachine, claim_id: str, target_state: ClaimLifecycleState
) -> None:
    sm.initialize(claim_id)
    sm.transition(claim_id, ClaimLifecycleState.VALIDATED, "Validated")
    sm.transition(claim_id, ClaimLifecycleState.VERIFYING, "Verifying")
    sm.transition(claim_id, target_state, f"Entered {target_state.value}")


def test_null_research_provider_returns_clear_empty_output():
    provider = NullResearchProvider()
    req = ResearchProviderInput(
        original_query="Test query",
        claim_id="CLM-1",
        claim_text="Some claim",
        sub_question_id="SUB-1",
        reason=RetryReason.HALLUCINATION,
        attempt_number=1,
    )
    out = provider.fetch_tie_breaker(req)
    assert out.sources == []
    assert out.extracted_claims == []
    assert out.provider_name == "null_research_provider"
    assert "No live research provider" in out.notes


def test_static_fixture_provider_supports_attempts_1_and_2():
    src1 = _make_source("SRC-101", "https://a.org/1", "Evidence one")
    src2 = _make_source("SRC-102", "https://b.org/2", "Evidence two")
    provider = StaticFixtureResearchProvider(
        fixtures={
            ("CLM-1", 1): [src1],
            ("CLM-1", 2): {"sources": [src2], "notes": "Second attempt tie-breaker"},
        }
    )

    req1 = ResearchProviderInput(
        original_query="Q",
        claim_id="CLM-1",
        claim_text="Claim",
        sub_question_id="SUB-1",
        reason=RetryReason.CONTRADICTION,
        attempt_number=1,
    )
    req2 = req1.model_copy(update={"attempt_number": 2})

    out1 = provider.fetch_tie_breaker(req1)
    out2 = provider.fetch_tie_breaker(req2)

    assert [s["source_id"] for s in out1.sources] == ["SRC-101"]
    assert [s["source_id"] for s in out2.sources] == ["SRC-102"]
    assert out2.notes == "Second attempt tie-breaker"


def test_successful_retry_adds_supporting_evidence_and_resolves():
    s_new_1 = _make_source("SRC-NEW-1", "https://docs.python.org/1", "Python 3.12 f-strings improved.")
    s_new_2 = _make_source("SRC-NEW-2", "https://peps.python.org/701", "PEP 701 formalizes f-string grammar.")
    provider = StaticFixtureResearchProvider(fixtures={("CLM-1", 1): [s_new_1, s_new_2]})
    verifier = FakeClaimVerifier({"SRC-NEW-1": "support", "SRC-NEW-2": "support"})
    router, sm, logger = _setup_router(provider, verifier)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim = _make_claim("CLM-1", "Python 3.12 improved f-string syntax.")
    evidence = {
        "supporting_sources": [],
        "contradicting_sources": [],
        "unrelated_sources": [_make_source("SRC-OLD", "https://old.org/0", "Unrelated redis caching.")],
    }

    res = router.execute_retry(claim, evidence, RetryReason.HALLUCINATION, current_retry_count=0)

    assert res.outcome == RetryOutcome.NEW_EVIDENCE_VERIFIED
    assert res.attempt_number == 1
    assert res.resolved is True
    assert res.updated_effective_status == "supported"
    assert res.added_supporting_sources == ["SRC-NEW-1", "SRC-NEW-2"]
    assert [s["source_id"] for s in evidence["supporting_sources"]] == ["SRC-NEW-1", "SRC-NEW-2"]
    assert sm.get_state("CLM-1") == ClaimLifecycleState.VERIFIED_SUPPORTED
    assert sm.get_dispatched_retries("CLM-1") == 1
    assert [r.to_state for r in logger.get_history("CLM-1")[-3:]] == [
        ClaimLifecycleState.RETRIEVING,
        ClaimLifecycleState.REVERIFYING,
        ClaimLifecycleState.VERIFIED_SUPPORTED,
    ]


def test_retry_adds_contradictory_evidence_and_exhausts_after_two_attempts():
    s_con_1 = _make_source("SRC-CON-1", "https://a.org/c1", "Refuting benchmark one.")
    s_con_2 = _make_source("SRC-CON-2", "https://b.org/c2", "Refuting benchmark two.")
    provider = StaticFixtureResearchProvider(
        fixtures={("CLM-1", 1): [s_con_1], ("CLM-1", 2): [s_con_2]}
    )
    verifier = FakeClaimVerifier({"SRC-CON-1": "contradict", "SRC-CON-2": "contradict"})
    router, sm, _ = _setup_router(provider, verifier)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim = _make_claim("CLM-1", "MongoDB never incurs cross-shard latency.")
    evidence = {"supporting_sources": [], "contradicting_sources": [], "unrelated_sources": []}

    history = router.run_retries(claim, evidence, RetryReason.HALLUCINATION)

    assert len(history) == 2
    assert history[0].added_contradicting_sources == ["SRC-CON-1"]
    assert history[0].updated_effective_status == "contradicted"
    assert history[0].resolved is False
    assert history[1].added_contradicting_sources == ["SRC-CON-2"]
    assert history[1].reason == RetryReason.CONTRADICTION
    assert sm.get_state("CLM-1") == ClaimLifecycleState.RETRY_EXHAUSTED
    assert sm.get_dispatched_retries("CLM-1") == 2


def test_provider_exception_counts_as_retry_and_preserves_error_distinct_from_contradiction():
    class FailingProvider:
        name = "failing_provider"

        def fetch_tie_breaker(self, request: ResearchProviderInput) -> ResearchProviderOutput:
            raise ConnectionError("Search backend offline")

    verifier = FakeClaimVerifier({})
    router, sm, logger = _setup_router(FailingProvider(), verifier)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim = _make_claim("CLM-1", "Unsupported claim.")
    evidence = {"supporting_sources": [], "contradicting_sources": [], "unrelated_sources": []}

    res1 = router.execute_retry(claim, evidence, RetryReason.HALLUCINATION, current_retry_count=0)
    assert res1.outcome == RetryOutcome.PROVIDER_ERROR
    assert res1.attempt_number == 1
    assert res1.resolved is False
    assert "ConnectionError: Search backend offline" in (res1.error or "")
    assert sm.get_state("CLM-1") == ClaimLifecycleState.RETRY_PROVIDER_FAILED
    assert sm.get_dispatched_retries("CLM-1") == 1

    res2 = router.execute_retry(claim, evidence, RetryReason.HALLUCINATION, current_retry_count=1)
    assert res2.outcome == RetryOutcome.PROVIDER_ERROR
    assert res2.attempt_number == 2
    assert sm.get_state("CLM-1") == ClaimLifecycleState.RETRY_EXHAUSTED
    assert sm.get_dispatched_retries("CLM-1") == 2

    last_meta = logger.get_history("CLM-1")[-1].metadata
    assert last_meta["exhaustion_reason"] == ExhaustionReason.PROVIDER_ERROR.value


def test_empty_provider_response_counts_as_retry_and_tracks_no_usable_sources():
    provider = NullResearchProvider()
    verifier = FakeClaimVerifier({})
    router, sm, logger = _setup_router(provider, verifier)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.CONTRADICTION_DETECTED)
    claim = _make_claim("CLM-1", "Contradicted claim.")
    evidence = {
        "supporting_sources": [_make_source("SRC-1", "https://s1.org", "Supports.")],
        "contradicting_sources": [_make_source("SRC-2", "https://s2.org", "Contradicts.")],
        "unrelated_sources": [],
    }

    history = router.run_retries(claim, evidence, RetryReason.CONTRADICTION)

    assert len(history) == 2
    assert all(r.outcome == RetryOutcome.NO_USABLE_NEW_SOURCES for r in history)
    assert sm.get_state("CLM-1") == ClaimLifecycleState.RETRY_EXHAUSTED
    assert sm.get_dispatched_retries("CLM-1") == 2
    assert logger.get_history("CLM-1")[-1].metadata["exhaustion_reason"] == (
        ExhaustionReason.NO_USABLE_NEW_SOURCES.value
    )


def test_malformed_sources_rejected_individually_while_valid_siblings_proceed():
    malformed_missing = {"source_id": "SRC-BAD-1", "url": "https://bad.org"}
    malformed_empty_text = _make_source("SRC-BAD-2", "https://bad.org/2", "   ")
    valid_src = _make_source("SRC-GOOD", "https://good.org/1", "Valid independent supporting evidence.")

    provider = StaticFixtureResearchProvider(
        fixtures={("CLM-1", 1): [malformed_missing, malformed_empty_text, valid_src]}
    )
    verifier = FakeClaimVerifier({"SRC-GOOD": "support"})
    router, sm, _ = _setup_router(provider, verifier)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim = _make_claim("CLM-1", "Valid claim.")
    evidence = {"supporting_sources": [], "contradicting_sources": [], "unrelated_sources": []}

    res = router.execute_retry(claim, evidence, RetryReason.HALLUCINATION, current_retry_count=0)

    assert res.new_sources_received == 3
    assert res.rejected_malformed_sources == 2
    assert len(res.rejection_details) == 2
    assert res.net_new_independent_sources == 1
    assert res.added_supporting_sources == ["SRC-GOOD"]
    assert sm.get_state("CLM-1") == ClaimLifecycleState.VERIFIED_PARTIAL


def test_duplicate_source_id_and_normalized_url_rejected():
    dup_id = _make_source("SRC-OLD", "https://completely-different.org", "Fresh text.")
    dup_url = _make_source("SRC-NEW-DUPURL", "HTTPS://OLD.ORG/path/", "Another fresh text.")
    unique_src = _make_source("SRC-UNIQUE", "https://unique.org/article", "Independent unique evidence.")

    provider = StaticFixtureResearchProvider(
        fixtures={("CLM-1", 1): [dup_id, dup_url, unique_src]}
    )
    verifier = FakeClaimVerifier({"SRC-UNIQUE": "support"})
    router, sm, _ = _setup_router(provider, verifier)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim = _make_claim("CLM-1", "Claim")
    evidence = {
        "supporting_sources": [],
        "contradicting_sources": [],
        "unrelated_sources": [_make_source("SRC-OLD", "https://old.org/path", "Existing unrelated text.")],
    }

    res = router.execute_retry(claim, evidence, RetryReason.HALLUCINATION, current_retry_count=0)

    assert res.rejected_duplicate_sources == 2
    assert res.net_new_independent_sources == 1
    assert [c["source_id"] for c in verifier.checked_calls] == ["SRC-UNIQUE"]


def test_similarity_filtering_and_no_reverification_of_prior_sources():
    existing_src = _make_source(
        "SRC-EXIST",
        "https://exist.org/1",
        "PostgreSQL version 16 improves vacuum freezing performance and write concurrency.",
    )
    redundant_src = _make_source(
        "SRC-SYNDICATED",
        "https://mirror.org/1",
        "PostgreSQL version 16 improves vacuum freezing performance and write concurrency.",
    )
    distinct_src = _make_source(
        "SRC-DISTINCT",
        "https://distinct.org/2",
        "Independent benchmark confirms lower index bloat in PostgreSQL 16.",
    )

    provider = StaticFixtureResearchProvider(
        fixtures={("CLM-1", 1): [redundant_src, distinct_src]}
    )
    verifier = FakeClaimVerifier({"SRC-DISTINCT": "support", "SRC-EXIST": "support"})
    router, sm, _ = _setup_router(provider, verifier, similarity_threshold=0.90)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.CONTRADICTION_DETECTED)
    claim = _make_claim("CLM-1", "PostgreSQL 16 improves vacuum performance.")
    evidence = {
        "supporting_sources": [existing_src],
        "contradicting_sources": [_make_source("SRC-CON", "https://con.org", "Unrelated conflict text about SQL.")],
        "unrelated_sources": [],
    }

    res = router.execute_retry(claim, evidence, RetryReason.CONTRADICTION, current_retry_count=0)

    assert res.rejected_duplicate_sources == 1
    assert any("semantically redundant" in msg for msg in res.rejection_details)
    assert res.net_new_independent_sources == 1
    # Must verify ONLY SRC-DISTINCT, never SRC-EXIST, SRC-CON, or SRC-SYNDICATED
    assert [c["source_id"] for c in verifier.checked_calls] == ["SRC-DISTINCT"]


def test_original_claim_text_preserved_and_max_two_dispatched_requests_enforced():
    dispatch_requests: List[ResearchProviderInput] = []

    class RecordingProvider:
        name = "recording_provider"

        def fetch_tie_breaker(self, request: ResearchProviderInput) -> ResearchProviderOutput:
            dispatch_requests.append(request)
            sid = f"SRC-ATTEMPT-{request.attempt_number}"
            return ResearchProviderOutput(
                sources=[_make_source(sid, f"https://p{request.attempt_number}.org", f"Unrelated text {request.attempt_number}")],
                extracted_claims=[],  # Intentionally empty: provider need not extract new claims
                provider_name=self.name,
            )

    verifier = FakeClaimVerifier({"SRC-ATTEMPT-1": "unrelated", "SRC-ATTEMPT-2": "unrelated"})
    router, sm, _ = _setup_router(RecordingProvider(), verifier)

    original_text = "Original unmutated claim about database durability."
    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim = _make_claim("CLM-1", original_text)
    evidence = {"supporting_sources": [], "contradicting_sources": [], "unrelated_sources": []}

    history = router.run_retries(claim, evidence, RetryReason.HALLUCINATION, original_query="Durability query")

    assert len(dispatch_requests) == 2
    assert [r.attempt_number for r in dispatch_requests] == [1, 2]
    assert all(r.claim_text == original_text for r in dispatch_requests)
    assert all(c["claim_text"] == original_text for c in verifier.checked_calls)
    assert len(history) == 2
    assert sm.get_state("CLM-1") == ClaimLifecycleState.RETRY_EXHAUSTED

    # Third retry attempt must be rejected
    with pytest.raises(RetryNotEligibleError):
        router.execute_retry(claim, evidence, RetryReason.HALLUCINATION)


def test_retry_eligibility_and_retry_count_mismatch_guards():
    provider = NullResearchProvider()
    verifier = FakeClaimVerifier({})
    router, sm, _ = _setup_router(provider, verifier)

    claim = _make_claim("CLM-1", "Supported claim")
    evidence = {"supporting_sources": [], "contradicting_sources": [], "unrelated_sources": []}

    assert not router.is_eligible("CLM-UNKNOWN")

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.VERIFIED_SUPPORTED)
    assert not router.is_eligible("CLM-1")
    with pytest.raises(RetryNotEligibleError):
        router.execute_retry(claim, evidence, RetryReason.HALLUCINATION)

    _init_claim_at(sm, "CLM-2", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim2 = _make_claim("CLM-2", "Needs retry")
    with pytest.raises(RetryNotEligibleError):
        router.execute_retry(claim2, evidence, RetryReason.HALLUCINATION, current_retry_count=1)


def test_evaluation_errors_preserved_and_not_silently_discarded():
    s_err = _make_source("SRC-ERR", "https://err.org/1", "Source causing quote hallucination.")
    provider = StaticFixtureResearchProvider(fixtures={("CLM-1", 1): [s_err]})
    verifier = FakeClaimVerifier(
        {"SRC-ERR": ValueError("Qwen returned a quotation not found in source evidence.")}
    )
    router, sm, _ = _setup_router(provider, verifier)

    _init_claim_at(sm, "CLM-1", ClaimLifecycleState.HALLUCINATION_DETECTED)
    claim = _make_claim("CLM-1", "Claim with verifier quote error.")
    evidence = {"supporting_sources": [], "contradicting_sources": [], "unrelated_sources": []}

    res = router.execute_retry(claim, evidence, RetryReason.HALLUCINATION, current_retry_count=0)

    assert res.outcome == RetryOutcome.NEW_EVIDENCE_VERIFIED
    assert res.added_unrelated_sources == ["SRC-ERR"]
    assert res.resolved is False
    assert len(evidence["evaluation_errors"]) == 1
    assert evidence["evaluation_errors"][0]["source_id"] == "SRC-ERR"
    assert evidence["evaluation_errors"][0]["attempt_number"] == 1
    assert "quotation not found" in evidence["evaluation_errors"][0]["error"]
