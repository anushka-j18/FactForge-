from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable

from .schemas import ResearchProviderInput, ResearchProviderOutput


@runtime_checkable
class ResearchProvider(Protocol):
    """Pluggable interface for retrieving tie-breaker or missing evidence during retries."""

    name: str

    def fetch_tie_breaker(
        self, request: ResearchProviderInput
    ) -> ResearchProviderOutput:
        ...


class NullResearchProvider:
    """Fallback provider used when no live Track 1 research agent is attached."""

    def __init__(self, name: str = "null_research_provider") -> None:
        self.name = name

    def fetch_tie_breaker(
        self, request: ResearchProviderInput
    ) -> ResearchProviderOutput:
        return ResearchProviderOutput(
            sources=[],
            extracted_claims=[],
            provider_name=self.name,
            notes=(
                "No live research provider is configured; "
                f"cannot fetch additional evidence for claim '{request.claim_id}' "
                f"(attempt {request.attempt_number})."
            ),
        )


FixtureValue = Union[
    ResearchProviderOutput,
    Dict[str, Any],
    List[Dict[str, Any]],
]


class StaticFixtureResearchProvider:
    """
    Deterministic research provider backed by predefined in-memory fixtures.

    Lookup priority for a request:
    1. `(claim_id, attempt_number)`
    2. `claim_id` (applies across attempts if attempt-specific entry is absent)
    """

    def __init__(
        self,
        fixtures: Optional[Dict[Union[str, Tuple[str, int]], FixtureValue]] = None,
        name: str = "static_fixture_research_provider",
    ) -> None:
        self.name = name
        self._fixtures: Dict[Union[str, Tuple[str, int]], FixtureValue] = (
            deepcopy(fixtures) if fixtures else {}
        )

    def fetch_tie_breaker(
        self, request: ResearchProviderInput
    ) -> ResearchProviderOutput:
        attempt_key = (request.claim_id, request.attempt_number)
        if attempt_key in self._fixtures:
            raw_entry = deepcopy(self._fixtures[attempt_key])
        elif request.claim_id in self._fixtures:
            raw_entry = deepcopy(self._fixtures[request.claim_id])
        else:
            return ResearchProviderOutput(
                sources=[],
                extracted_claims=[],
                provider_name=self.name,
                notes=(
                    f"No fixture entry found for claim '{request.claim_id}' "
                    f"on attempt {request.attempt_number}."
                ),
            )

        if isinstance(raw_entry, ResearchProviderOutput):
            return raw_entry

        if isinstance(raw_entry, list):
            return ResearchProviderOutput(
                sources=raw_entry,
                extracted_claims=[],
                provider_name=self.name,
                notes=f"Loaded {len(raw_entry)} fixture source(s).",
            )

        if isinstance(raw_entry, dict):
            payload = dict(raw_entry)
            payload.setdefault("provider_name", self.name)
            return ResearchProviderOutput.model_validate(payload)

        raise TypeError(
            f"Unsupported fixture value type for '{request.claim_id}': {type(raw_entry).__name__}"
        )
