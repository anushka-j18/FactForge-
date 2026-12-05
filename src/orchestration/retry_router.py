from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

from pydantic import ValidationError

from src.data.data_validator import ResearchDataValidator
from src.verification.claim_verifier import ClaimVerifier

from .research_provider import ResearchProvider
from .schemas import (
    ClaimLifecycleState,
    ExhaustionReason,
    ResearchProviderInput,
    ResearchProviderOutput,
    ResearchSourcePayload,
    RetryOutcome,
    RetryReason,
    RetryRequest,
    RetryResult,
)
from .state_machine import (
    ClaimStateMachine,
    InvalidStateTransitionError,
    TransitionLogger,
)


class RetryNotEligibleError(InvalidStateTransitionError):
    """Raised when a claim is not eligible for retry or has reached MAX_RETRIES."""


class RetryRouter:
    """
    Bounded retry controller for contradicted or unsupported claims.

    Coordinates pluggable ResearchProvider retrieval, source validation,
    duplicate/similarity filtering, and incremental ClaimVerifier re-checking
    while enforcing a strict maximum of 2 dispatched provider requests per claim.
    """

    MAX_RETRIES: int = 2
    RETRYABLE_STATES = frozenset(
        {
            ClaimLifecycleState.CONTRADICTION_DETECTED,
            ClaimLifecycleState.HALLUCINATION_DETECTED,
            ClaimLifecycleState.RETRY_NO_NEW_SOURCES,
            ClaimLifecycleState.RETRY_PROVIDER_FAILED,
        }
    )

    def __init__(
        self,
        research_provider: ResearchProvider,
        claim_verifier: ClaimVerifier,
        data_validator: ResearchDataValidator,
        state_machine: ClaimStateMachine,
        transition_logger: TransitionLogger,
        similarity_threshold: float = 0.90,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        if not isinstance(max_retries, int) or max_retries < 0 or max_retries > self.MAX_RETRIES:
            raise ValueError(
                f"max_retries must be an integer between 0 and {self.MAX_RETRIES}."
            )
        if state_machine.max_retries != max_retries:
            raise ValueError(
                f"state_machine.max_retries ({state_machine.max_retries}) must match "
                f"RetryRouter max_retries ({max_retries})."
            )
        self.provider = research_provider
        self.verifier = claim_verifier
        self.validator = data_validator
        self.state_machine = state_machine
        self.logger = transition_logger
        self.similarity_threshold = similarity_threshold
        self.max_retries = max_retries

    @staticmethod
    def normalize_url(url: str) -> str:
        stripped = (url or "").strip()
        if not stripped:
            return ""
        try:
            parts = urlsplit(stripped)
        except ValueError:
            return stripped.split("#", 1)[0].rstrip("/").casefold()
        if not parts.scheme and not parts.netloc:
            return stripped.split("#", 1)[0].rstrip("/").casefold()
        return urlunsplit(
            (
                parts.scheme.casefold(),
                parts.netloc.casefold(),
                parts.path.rstrip("/"),
                parts.query,
                "",
            )
        )

    @staticmethod
    def compute_effective_status(
        supporting_count: int, contradicting_count: int
    ) -> Literal["supported", "partially_supported", "contradicted", "unsupported"]:
        if contradicting_count > 0:
            return "contradicted"
        if supporting_count >= 2:
            return "supported"
        if supporting_count == 1:
            return "partially_supported"
        return "unsupported"

    def is_eligible(
        self, claim_id: str, current_retry_count: Optional[int] = None
    ) -> bool:
        try:
            state = self.state_machine.get_state(claim_id)
            dispatched = self.state_machine.get_dispatched_retries(claim_id)
        except KeyError:
            return False

        if state not in self.RETRYABLE_STATES:
            return False
        if not self.state_machine.can_retry(claim_id):
            return False
        if current_retry_count is not None and current_retry_count != dispatched:
            return False
        return dispatched < self.max_retries

    def _record_transition(
        self,
        claim_id: str,
        to_state: ClaimLifecycleState,
        reason: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        record = self.state_machine.transition(
            claim_id=claim_id,
            to_state=to_state,
            reason=reason,
            metadata=metadata,
        )
        if self.logger is not self.state_machine.logger:
            self.logger.record(
                claim_id=record.claim_id,
                from_state=record.from_state,
                to_state=record.to_state,
                reason=record.reason,
                attempt_number=record.attempt_number,
                metadata=record.metadata,
                timestamp=record.timestamp,
            )

    def _validate_single_source(self, source: Any, index: int) -> Tuple[bool, str]:
        if not isinstance(source, dict):
            return False, f"Source at index {index} rejected: must be a dictionary."

        missing = self.validator.SOURCE_FIELDS - set(source.keys())
        if missing:
            missing_list = ", ".join(sorted(missing))
            return (
                False,
                f"Source at index {index} rejected: missing required field(s): {missing_list}.",
            )

        for field in ("source_id", "url", "domain", "title", "raw_text"):
            if not isinstance(source.get(field), str):
                return (
                    False,
                    f"Source '{source.get('source_id', f'index-{index}')}' rejected: {field} must be a string.",
                )

        try:
            ResearchSourcePayload.model_validate(source)
        except ValidationError as exc:
            return (
                False,
                f"Source '{source.get('source_id', f'index-{index}')}' rejected: {exc.errors()[0]['msg']}.",
            )

        return True, ""

    def _collect_existing_sources(
        self, current_evidence: Dict[str, Any]
    ) -> Tuple[List[Dict[str, Any]], set[str], set[str]]:
        existing: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_urls: set[str] = set()

        for bucket in ("supporting_sources", "contradicting_sources", "unrelated_sources"):
            for src in current_evidence.get(bucket, []):
                if not isinstance(src, dict):
                    continue
                sid = str(src.get("source_id", "")).strip()
                url = str(src.get("url", ""))
                if sid:
                    seen_ids.add(sid)
                if url.strip():
                    seen_urls.add(self.normalize_url(url))
                existing.append(src)

        return existing, seen_ids, seen_urls

    def execute_retry(
        self,
        claim: Dict[str, Any],
        current_evidence: Dict[str, Any],
        reason: RetryReason | str,
        current_retry_count: Optional[int] = None,
        original_query: str = "",
        question_text: str = "",
    ) -> RetryResult:
        claim_id = str(claim.get("claim_id", "")).strip()
        if not claim_id:
            raise ValueError("Claim must contain a non-empty 'claim_id'.")

        retry_reason = reason if isinstance(reason, RetryReason) else RetryReason(reason)
        dispatched_before = self.state_machine.get_dispatched_retries(claim_id)

        if current_retry_count is not None and current_retry_count != dispatched_before:
            raise RetryNotEligibleError(
                f"Retry count mismatch for claim '{claim_id}': caller passed "
                f"{current_retry_count}, state machine tracks {dispatched_before}."
            )

        if not self.is_eligible(claim_id, current_retry_count=dispatched_before):
            raise RetryNotEligibleError(
                f"Claim '{claim_id}' in state '{self.state_machine.get_state(claim_id).value}' "
                f"with {dispatched_before}/{self.max_retries} dispatched retries is not eligible for retry."
            )

        existing_sources, seen_ids, seen_urls = self._collect_existing_sources(current_evidence)
        supporting_ids = [
            s.get("source_id") for s in current_evidence.get("supporting_sources", []) if s.get("source_id")
        ]
        contradicting_ids = [
            s.get("source_id") for s in current_evidence.get("contradicting_sources", []) if s.get("source_id")
        ]
        unrelated_ids = [
            s.get("source_id") for s in current_evidence.get("unrelated_sources", []) if s.get("source_id")
        ]
        current_status = self.compute_effective_status(
            len(supporting_ids), len(contradicting_ids)
        )

        next_attempt = dispatched_before + 1
        retry_request = RetryRequest(
            claim_id=claim_id,
            sub_question_id=str(claim.get("sub_question_id", "UNKNOWN")),
            reason=retry_reason,
            attempt_number=next_attempt,
            supporting_sources=supporting_ids,
            contradicting_sources=contradicting_ids,
            description=f"Retry attempt {next_attempt} triggered by {retry_reason.value}.",
        )

        self._record_transition(
            claim_id=claim_id,
            to_state=ClaimLifecycleState.RETRY_QUEUED,
            reason=retry_request.description,
            metadata={"reason": retry_reason.value, "target_attempt": next_attempt},
        )
        self._record_transition(
            claim_id=claim_id,
            to_state=ClaimLifecycleState.RETRIEVING,
            reason=f"Dispatched retry request {next_attempt} to provider '{getattr(self.provider, 'name', 'unknown')}'.",
            metadata={"provider": getattr(self.provider, "name", "unknown")},
        )

        provider_input = ResearchProviderInput(
            original_query=original_query or str(claim.get("claim_text", "")),
            claim_id=claim_id,
            claim_text=str(claim.get("claim_text", claim.get("text", ""))),
            sub_question_id=str(claim.get("sub_question_id", "UNKNOWN")),
            question_text=question_text,
            reason=retry_reason,
            attempt_number=next_attempt,
            existing_source_ids=sorted(seen_ids),
            existing_urls=sorted(seen_urls),
            supporting_sources=supporting_ids,
            contradicting_sources=contradicting_ids,
        )

        try:
            raw_output = self.provider.fetch_tie_breaker(provider_input)
            provider_output = (
                raw_output
                if isinstance(raw_output, ResearchProviderOutput)
                else ResearchProviderOutput.model_validate(raw_output)
            )
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            self._record_transition(
                claim_id=claim_id,
                to_state=ClaimLifecycleState.RETRY_PROVIDER_FAILED,
                reason=f"Provider request {next_attempt} failed: {error_msg}",
                metadata={"error": error_msg},
            )
            if next_attempt >= self.max_retries:
                self._record_transition(
                    claim_id=claim_id,
                    to_state=ClaimLifecycleState.RETRY_EXHAUSTED,
                    reason="Maximum retries reached after provider failure.",
                    metadata={
                        "exhaustion_reason": ExhaustionReason.PROVIDER_ERROR.value,
                        "error": error_msg,
                    },
                )
            return RetryResult(
                claim_id=claim_id,
                attempt_number=next_attempt,
                reason=retry_reason,
                outcome=RetryOutcome.PROVIDER_ERROR,
                updated_effective_status=current_status,
                resolved=False,
                error=error_msg,
            )

        raw_sources = provider_output.sources
        rejected_malformed = 0
        rejected_duplicate = 0
        rejection_details: List[str] = []
        unique_candidates: List[Dict[str, Any]] = []

        for idx, src in enumerate(raw_sources):
            is_valid, err_msg = self._validate_single_source(src, idx)
            if not is_valid:
                rejected_malformed += 1
                rejection_details.append(err_msg)
                continue

            sid = src["source_id"].strip()
            norm_url = self.normalize_url(src["url"])
            if sid in seen_ids:
                rejected_duplicate += 1
                rejection_details.append(
                    f"Source '{sid}' rejected: duplicate source_id."
                )
                continue
            if norm_url and norm_url in seen_urls:
                rejected_duplicate += 1
                rejection_details.append(
                    f"Source '{sid}' rejected: duplicate URL '{src['url']}'."
                )
                continue

            seen_ids.add(sid)
            if norm_url:
                seen_urls.add(norm_url)
            unique_candidates.append(deepcopy(src))

        net_new_sources: List[Dict[str, Any]] = []
        if unique_candidates:
            existing_with_text = [
                s for s in existing_sources if isinstance(s.get("raw_text"), str) and s["raw_text"].strip()
            ]
            combined = existing_with_text + unique_candidates
            independent_combined = self.verifier.filter_independent_sources(
                combined, threshold=self.similarity_threshold
            )
            kept_ids = {s.get("source_id") for s in independent_combined}
            existing_id_set = {s.get("source_id") for s in existing_with_text}

            for candidate in unique_candidates:
                cid = candidate["source_id"]
                if cid in kept_ids and cid not in existing_id_set:
                    net_new_sources.append(candidate)
                else:
                    rejected_duplicate += 1
                    rejection_details.append(
                        f"Source '{cid}' rejected: semantically redundant (similarity >= {self.similarity_threshold})."
                    )

        if not net_new_sources:
            self._record_transition(
                claim_id=claim_id,
                to_state=ClaimLifecycleState.RETRY_NO_NEW_SOURCES,
                reason="Provider returned no usable net-new independent sources.",
                metadata={
                    "new_sources_received": len(raw_sources),
                    "rejected_malformed_sources": rejected_malformed,
                    "rejected_duplicate_sources": rejected_duplicate,
                    "rejection_details": rejection_details,
                },
            )
            if next_attempt >= self.max_retries:
                self._record_transition(
                    claim_id=claim_id,
                    to_state=ClaimLifecycleState.RETRY_EXHAUSTED,
                    reason="Maximum retries reached without obtaining usable new sources.",
                    metadata={
                        "exhaustion_reason": ExhaustionReason.NO_USABLE_NEW_SOURCES.value,
                    },
                )
            return RetryResult(
                claim_id=claim_id,
                attempt_number=next_attempt,
                reason=retry_reason,
                outcome=RetryOutcome.NO_USABLE_NEW_SOURCES,
                new_sources_received=len(raw_sources),
                rejected_malformed_sources=rejected_malformed,
                rejected_duplicate_sources=rejected_duplicate,
                rejection_details=rejection_details,
                net_new_independent_sources=0,
                updated_effective_status=current_status,
                resolved=False,
            )

        self._record_transition(
            claim_id=claim_id,
            to_state=ClaimLifecycleState.REVERIFYING,
            reason=f"Re-verifying original claim against {len(net_new_sources)} net-new independent source(s).",
            metadata={"net_new_source_ids": [s["source_id"] for s in net_new_sources]},
        )

        added_supporting: List[str] = []
        added_contradicting: List[str] = []
        added_unrelated: List[str] = []

        current_evidence.setdefault("supporting_sources", [])
        current_evidence.setdefault("contradicting_sources", [])
        current_evidence.setdefault("unrelated_sources", [])
        current_evidence.setdefault("verified_evidence", [])
        current_evidence.setdefault("evaluation_errors", [])

        use_detailed = callable(getattr(self.verifier, "evaluate_entailment", None))
        original_claim_snapshot = deepcopy(claim)
        try:
            for src in net_new_sources:
                verdict = ""
                ev_quote = ""
                reasoning = ""
                try:
                    if use_detailed:
                        ev_res = self.verifier.evaluate_entailment(original_claim_snapshot, src)
                        relation = ev_res["relation"]
                        verdict = str(ev_res.get("verdict", ""))
                        ev_quote = str(ev_res.get("evidence_quote", ""))
                        reasoning = str(ev_res.get("reasoning", ""))
                    else:
                        relation = self.verifier.check_entailment(original_claim_snapshot, src)
                except ValueError as exc:
                    relation = "unrelated"
                    current_evidence["evaluation_errors"].append(
                        {
                            "source_id": src.get("source_id"),
                            "attempt_number": next_attempt,
                            "error": str(exc),
                        }
                    )
                else:
                    current_evidence["verified_evidence"].append(
                        {
                            "source_id": str(src.get("source_id", "")),
                            "relation": relation,
                            "verdict": verdict,
                            "evidence_quote": ev_quote,
                            "reasoning": reasoning,
                            "attempt_number": next_attempt,
                        }
                    )

                if relation == "support":
                    current_evidence["supporting_sources"].append(src)
                    added_supporting.append(src["source_id"])
                elif relation == "contradict":
                    current_evidence["contradicting_sources"].append(src)
                    added_contradicting.append(src["source_id"])
                else:
                    current_evidence["unrelated_sources"].append(src)
                    added_unrelated.append(src["source_id"])
        except Exception as exc:
            self._record_transition(
                claim_id=claim_id,
                to_state=ClaimLifecycleState.FAILED,
                reason=f"Fatal verification exception during retry {next_attempt}: {type(exc).__name__}: {exc}",
                metadata={"error": f"{type(exc).__name__}: {exc}"},
            )
            raise

        total_sup = len(current_evidence["supporting_sources"])
        total_con = len(current_evidence["contradicting_sources"])
        updated_status = self.compute_effective_status(total_sup, total_con)
        resolved = updated_status in ("supported", "partially_supported")

        if updated_status == "supported":
            self._record_transition(
                claim_id=claim_id,
                to_state=ClaimLifecycleState.VERIFIED_SUPPORTED,
                reason="Claim supported by >=2 independent sources after retry.",
                metadata={"supporting_sources": [s.get("source_id") for s in current_evidence["supporting_sources"]]},
            )
        elif updated_status == "partially_supported":
            self._record_transition(
                claim_id=claim_id,
                to_state=ClaimLifecycleState.VERIFIED_PARTIAL,
                reason="Claim supported by 1 independent source with no contradictions after retry.",
                metadata={"supporting_sources": [s.get("source_id") for s in current_evidence["supporting_sources"]]},
            )
        elif updated_status == "contradicted":
            self._record_transition(
                claim_id=claim_id,
                to_state=ClaimLifecycleState.CONTRADICTION_DETECTED,
                reason="Contradicting evidence remains after retry verification.",
                metadata={
                    "supporting_sources": [s.get("source_id") for s in current_evidence["supporting_sources"]],
                    "contradicting_sources": [s.get("source_id") for s in current_evidence["contradicting_sources"]],
                },
            )
            if next_attempt >= self.max_retries:
                self._record_transition(
                    claim_id=claim_id,
                    to_state=ClaimLifecycleState.RETRY_EXHAUSTED,
                    reason="Maximum retries reached while claim remains contradicted.",
                    metadata={"exhaustion_reason": ExhaustionReason.UNRESOLVED_AFTER_NEW_EVIDENCE.value},
                )
        else:
            self._record_transition(
                claim_id=claim_id,
                to_state=ClaimLifecycleState.HALLUCINATION_DETECTED,
                reason="Claim remains unsupported after retry verification.",
                metadata={"unrelated_sources": unrelated_ids + added_unrelated},
            )
            if next_attempt >= self.max_retries:
                self._record_transition(
                    claim_id=claim_id,
                    to_state=ClaimLifecycleState.RETRY_EXHAUSTED,
                    reason="Maximum retries reached while claim remains unsupported.",
                    metadata={"exhaustion_reason": ExhaustionReason.UNRESOLVED_AFTER_NEW_EVIDENCE.value},
                )

        return RetryResult(
            claim_id=claim_id,
            attempt_number=next_attempt,
            reason=retry_reason,
            outcome=RetryOutcome.NEW_EVIDENCE_VERIFIED,
            new_sources_received=len(raw_sources),
            rejected_malformed_sources=rejected_malformed,
            rejected_duplicate_sources=rejected_duplicate,
            rejection_details=rejection_details,
            net_new_independent_sources=len(net_new_sources),
            added_supporting_sources=added_supporting,
            added_contradicting_sources=added_contradicting,
            added_unrelated_sources=added_unrelated,
            updated_effective_status=updated_status,
            resolved=resolved,
        )

    def run_retries(
        self,
        claim: Dict[str, Any],
        current_evidence: Dict[str, Any],
        reason: RetryReason | str,
        original_query: str = "",
        question_text: str = "",
    ) -> List[RetryResult]:
        """Execute bounded retries for a claim until resolved or MAX_RETRIES is exhausted."""
        claim_id = str(claim.get("claim_id", "")).strip()
        history: List[RetryResult] = []
        active_reason = reason if isinstance(reason, RetryReason) else RetryReason(reason)

        while self.is_eligible(claim_id):
            dispatched = self.state_machine.get_dispatched_retries(claim_id)
            result = self.execute_retry(
                claim=claim,
                current_evidence=current_evidence,
                reason=active_reason,
                current_retry_count=dispatched,
                original_query=original_query,
                question_text=question_text,
            )
            history.append(result)
            if result.resolved:
                break
            if result.updated_effective_status == "contradicted":
                active_reason = RetryReason.CONTRADICTION
            elif result.updated_effective_status == "unsupported":
                active_reason = RetryReason.HALLUCINATION

        return history
