from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, List, Optional

from .schemas import ClaimLifecycleState, StateTransitionRecord


class InvalidStateTransitionError(ValueError):
    """Raised when an illegal claim lifecycle transition or retry overflow is attempted."""


class TransitionLogger:
    """Append-only audit log of claim lifecycle state transitions."""

    def __init__(self) -> None:
        self._records: List[StateTransitionRecord] = []

    def record(
        self,
        claim_id: str,
        from_state: Optional[ClaimLifecycleState],
        to_state: ClaimLifecycleState,
        reason: str,
        attempt_number: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> StateTransitionRecord:
        entry = StateTransitionRecord(
            claim_id=claim_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            attempt_number=attempt_number,
            timestamp=timestamp or datetime.now(timezone.utc),
            metadata=deepcopy(metadata) if metadata else {},
        )
        self._records.append(entry)
        return entry

    def get_history(self, claim_id: Optional[str] = None) -> List[StateTransitionRecord]:
        if claim_id is None:
            return list(self._records)
        return [record for record in self._records if record.claim_id == claim_id]

    def count(self, claim_id: Optional[str] = None) -> int:
        if claim_id is None:
            return len(self._records)
        return sum(1 for record in self._records if record.claim_id == claim_id)


class ClaimStateMachine:
    """
    Deterministic finite state machine governing claim verification and bounded retries.
    Independent of LLM and research-provider implementations.
    """

    MAX_RETRIES: int = 2

    TERMINAL_STATES: FrozenSet[ClaimLifecycleState] = frozenset(
        {
            ClaimLifecycleState.VALIDATION_FAILED,
            ClaimLifecycleState.VERIFIED_SUPPORTED,
            ClaimLifecycleState.VERIFIED_PARTIAL,
            ClaimLifecycleState.RETRY_EXHAUSTED,
            ClaimLifecycleState.FAILED,
        }
    )

    ALLOWED_TRANSITIONS: Dict[
        Optional[ClaimLifecycleState], FrozenSet[ClaimLifecycleState]
    ] = {
        None: frozenset({ClaimLifecycleState.PENDING}),
        ClaimLifecycleState.PENDING: frozenset(
            {
                ClaimLifecycleState.VALIDATED,
                ClaimLifecycleState.VALIDATION_FAILED,
            }
        ),
        ClaimLifecycleState.VALIDATED: frozenset({ClaimLifecycleState.VERIFYING}),
        ClaimLifecycleState.VERIFYING: frozenset(
            {
                ClaimLifecycleState.VERIFIED_SUPPORTED,
                ClaimLifecycleState.VERIFIED_PARTIAL,
                ClaimLifecycleState.CONTRADICTION_DETECTED,
                ClaimLifecycleState.HALLUCINATION_DETECTED,
                ClaimLifecycleState.FAILED,
            }
        ),
        ClaimLifecycleState.CONTRADICTION_DETECTED: frozenset(
            {
                ClaimLifecycleState.RETRY_QUEUED,
                ClaimLifecycleState.RETRY_EXHAUSTED,
            }
        ),
        ClaimLifecycleState.HALLUCINATION_DETECTED: frozenset(
            {
                ClaimLifecycleState.RETRY_QUEUED,
                ClaimLifecycleState.RETRY_EXHAUSTED,
            }
        ),
        ClaimLifecycleState.RETRY_QUEUED: frozenset({ClaimLifecycleState.RETRIEVING}),
        ClaimLifecycleState.RETRIEVING: frozenset(
            {
                ClaimLifecycleState.REVERIFYING,
                ClaimLifecycleState.RETRY_NO_NEW_SOURCES,
                ClaimLifecycleState.RETRY_PROVIDER_FAILED,
            }
        ),
        ClaimLifecycleState.RETRY_NO_NEW_SOURCES: frozenset(
            {
                ClaimLifecycleState.RETRY_QUEUED,
                ClaimLifecycleState.RETRY_EXHAUSTED,
            }
        ),
        ClaimLifecycleState.RETRY_PROVIDER_FAILED: frozenset(
            {
                ClaimLifecycleState.RETRY_QUEUED,
                ClaimLifecycleState.RETRY_EXHAUSTED,
            }
        ),
        ClaimLifecycleState.REVERIFYING: frozenset(
            {
                ClaimLifecycleState.VERIFIED_SUPPORTED,
                ClaimLifecycleState.VERIFIED_PARTIAL,
                ClaimLifecycleState.CONTRADICTION_DETECTED,
                ClaimLifecycleState.HALLUCINATION_DETECTED,
                ClaimLifecycleState.FAILED,
            }
        ),
        ClaimLifecycleState.VALIDATION_FAILED: frozenset(),
        ClaimLifecycleState.VERIFIED_SUPPORTED: frozenset(),
        ClaimLifecycleState.VERIFIED_PARTIAL: frozenset(),
        ClaimLifecycleState.RETRY_EXHAUSTED: frozenset(),
        ClaimLifecycleState.FAILED: frozenset(),
    }

    def __init__(
        self,
        logger: Optional[TransitionLogger] = None,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        if not isinstance(max_retries, int) or max_retries < 0 or max_retries > self.MAX_RETRIES:
            raise ValueError(
                f"max_retries must be an integer between 0 and {self.MAX_RETRIES}."
            )
        self.logger = logger if logger is not None else TransitionLogger()
        self.max_retries = max_retries
        self._states: Dict[str, ClaimLifecycleState] = {}
        self._dispatched_retries: Dict[str, int] = {}

    def initialize(
        self,
        claim_id: str,
        reason: str = "Claim registered for orchestration.",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> StateTransitionRecord:
        if claim_id in self._states:
            raise InvalidStateTransitionError(
                f"Claim '{claim_id}' is already initialized in state '{self._states[claim_id].value}'."
            )
        return self.transition(
            claim_id=claim_id,
            to_state=ClaimLifecycleState.PENDING,
            reason=reason,
            metadata=metadata,
        )

    def get_state(self, claim_id: str) -> ClaimLifecycleState:
        if claim_id not in self._states:
            raise KeyError(f"Unknown claim_id: {claim_id}")
        return self._states[claim_id]

    def get_dispatched_retries(self, claim_id: str) -> int:
        if claim_id not in self._dispatched_retries:
            raise KeyError(f"Unknown claim_id: {claim_id}")
        return self._dispatched_retries[claim_id]

    def is_terminal(self, claim_id: str) -> bool:
        return self.get_state(claim_id) in self.TERMINAL_STATES

    def can_retry(self, claim_id: str) -> bool:
        if claim_id not in self._states:
            return False
        if self.is_terminal(claim_id):
            return False
        return self._dispatched_retries[claim_id] < self.max_retries

    def get_history(self, claim_id: Optional[str] = None) -> List[StateTransitionRecord]:
        return self.logger.get_history(claim_id=claim_id)

    def transition(
        self,
        claim_id: str,
        to_state: ClaimLifecycleState,
        reason: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> StateTransitionRecord:
        from_state = self._states.get(claim_id)

        if from_state in self.TERMINAL_STATES:
            raise InvalidStateTransitionError(
                f"Cannot transition claim '{claim_id}' out of terminal state '{from_state.value}' to '{to_state.value}'."
            )

        allowed_targets = self.ALLOWED_TRANSITIONS.get(from_state, frozenset())
        if to_state not in allowed_targets:
            from_label = from_state.value if from_state is not None else "None"
            raise InvalidStateTransitionError(
                f"Illegal transition for claim '{claim_id}': {from_label} -> {to_state.value}."
            )

        current_retries = self._dispatched_retries.get(claim_id, 0)

        if to_state == ClaimLifecycleState.RETRY_QUEUED and current_retries >= self.max_retries:
            raise InvalidStateTransitionError(
                f"Cannot queue retry for claim '{claim_id}': retry limit ({self.max_retries}) already reached."
            )

        if to_state == ClaimLifecycleState.RETRY_EXHAUSTED and current_retries < self.max_retries:
            raise InvalidStateTransitionError(
                f"Cannot mark claim '{claim_id}' as retry_exhausted with {current_retries}/{self.max_retries} dispatched retries."
            )

        next_retries = current_retries
        if to_state == ClaimLifecycleState.RETRIEVING:
            if current_retries >= self.max_retries:
                raise InvalidStateTransitionError(
                    f"Cannot dispatch retry for claim '{claim_id}': max_retries ({self.max_retries}) exceeded."
                )
            next_retries = current_retries + 1

        record = self.logger.record(
            claim_id=claim_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            attempt_number=next_retries,
            metadata=metadata,
        )
        self._states[claim_id] = to_state
        self._dispatched_retries[claim_id] = next_retries
        return record
