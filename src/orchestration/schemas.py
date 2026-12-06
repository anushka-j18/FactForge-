from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} cannot be empty or whitespace.")
    return value


class ClaimLifecycleState(str, Enum):
    """Explicit lifecycle states for a claim inside Track 3 orchestration."""

    PENDING = "pending"
    VALIDATED = "validated"
    VALIDATION_FAILED = "validation_failed"
    VERIFYING = "verifying"
    VERIFIED_SUPPORTED = "verified_supported"
    VERIFIED_PARTIAL = "verified_partial"
    CONTRADICTION_DETECTED = "contradiction_detected"
    HALLUCINATION_DETECTED = "hallucination_detected"
    RETRY_QUEUED = "retry_queued"
    RETRIEVING = "retrieving"
    RETRY_NO_NEW_SOURCES = "retry_no_new_sources"
    RETRY_PROVIDER_FAILED = "retry_provider_failed"
    REVERIFYING = "re_verifying"
    RETRY_EXHAUSTED = "retry_exhausted"
    FAILED = "failed"


class RetryReason(str, Enum):
    CONTRADICTION = "contradiction"
    HALLUCINATION = "hallucination"


class RetryOutcome(str, Enum):
    NEW_EVIDENCE_VERIFIED = "new_evidence_verified"
    NO_USABLE_NEW_SOURCES = "no_usable_new_sources"
    PROVIDER_ERROR = "provider_error"


class ExhaustionReason(str, Enum):
    UNRESOLVED_AFTER_NEW_EVIDENCE = "unresolved_after_new_evidence"
    NO_USABLE_NEW_SOURCES = "no_usable_new_sources"
    PROVIDER_ERROR = "provider_error"


class StateTransitionRecord(BaseModel):
    """Immutable-style record capturing a single claim state transition."""

    model_config = ConfigDict(frozen=True)

    claim_id: str = Field(min_length=1)
    from_state: Optional[ClaimLifecycleState] = None
    to_state: ClaimLifecycleState
    reason: str = Field(min_length=1)
    attempt_number: int = Field(default=0, ge=0, le=2)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("claim_id", "reason")
    @classmethod
    def _validate_text_fields(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, info.field_name)

    @field_validator("timestamp")
    @classmethod
    def _validate_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware.")
        return value.astimezone(timezone.utc)


class ResearchSourcePayload(BaseModel):
    """
    Source record contract aligned with ResearchDataValidator.SOURCE_FIELDS
    plus optional metadata observed in sample research outputs.
    """

    source_id: str = Field(min_length=1)
    url: str
    domain: str
    title: str
    raw_text: str = Field(min_length=1)
    published_date: Optional[str] = None
    fetched_at: Optional[str] = None
    is_independent: Optional[bool] = None

    @field_validator("source_id", "raw_text")
    @classmethod
    def _validate_required_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, info.field_name)


class ResearchProviderInput(BaseModel):
    """Request payload sent to a pluggable research provider for a bounded retry."""

    original_query: str = Field(min_length=1)
    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    question_text: str = ""
    reason: RetryReason
    attempt_number: int = Field(ge=1, le=2)
    existing_source_ids: List[str] = Field(default_factory=list)
    existing_urls: List[str] = Field(default_factory=list)
    supporting_sources: List[str] = Field(default_factory=list)
    contradicting_sources: List[str] = Field(default_factory=list)

    @field_validator("original_query", "claim_id", "claim_text", "sub_question_id")
    @classmethod
    def _validate_required_strings(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, info.field_name)


class ResearchProviderOutput(BaseModel):
    """
    Response returned by a pluggable research provider.
    `sources` keeps raw dicts so malformed items can be rejected and logged individually.
    `extracted_claims` is optional and never required to re-verify the original claim.
    """

    sources: List[Dict[str, Any]] = Field(default_factory=list)
    extracted_claims: List[Dict[str, Any]] = Field(default_factory=list)
    provider_name: str = "unknown"
    notes: str = ""


class RetryRequest(BaseModel):
    claim_id: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    reason: RetryReason
    attempt_number: int = Field(ge=1, le=2)
    supporting_sources: List[str] = Field(default_factory=list)
    contradicting_sources: List[str] = Field(default_factory=list)
    description: str = ""

    @field_validator("claim_id", "sub_question_id")
    @classmethod
    def _validate_ids(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, info.field_name)


class RetryResult(BaseModel):
    claim_id: str = Field(min_length=1)
    attempt_number: int = Field(ge=1, le=2)
    reason: RetryReason
    outcome: RetryOutcome
    new_sources_received: int = Field(default=0, ge=0)
    rejected_malformed_sources: int = Field(default=0, ge=0)
    rejected_duplicate_sources: int = Field(default=0, ge=0)
    rejection_details: List[str] = Field(default_factory=list)
    net_new_independent_sources: int = Field(default=0, ge=0)
    added_supporting_sources: List[str] = Field(default_factory=list)
    added_contradicting_sources: List[str] = Field(default_factory=list)
    added_unrelated_sources: List[str] = Field(default_factory=list)
    updated_effective_status: Literal[
        "supported", "partially_supported", "contradicted", "unsupported"
    ]
    resolved: bool
    error: Optional[str] = None


class ConfidenceBreakdown(BaseModel):
    source_agreement: float = Field(ge=0.0, le=1.0)
    independent_diversity: float = Field(ge=0.0, le=1.0)
    source_authority_heuristic: float = Field(ge=0.0, le=1.0)
    recency: float = Field(ge=0.0, le=1.0)
    retrieval_signal: float = Field(ge=0.0, le=1.0)
    insufficient_evidence_ratio: float = Field(ge=0.0, le=1.0)
    contradiction_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    retry_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    error_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_weighted_score: float = Field(ge=0.0, le=1.0)
    applied_cap: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    final_score: float = Field(ge=0.0, le=1.0)
    measured_weight_fraction: float = Field(ge=0.0, le=1.0)
    fallback_weight_fraction: float = Field(ge=0.0, le=1.0)
    confidence_basis: Literal["measured", "partial_fallback", "mostly_fallback"]
    missing_metadata_fields: List[str] = Field(default_factory=list)
    fallback_parameters: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class ConfidenceScore(BaseModel):
    claim_id: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    label: Literal["HIGH", "MEDIUM", "LOW"]
    breakdown: ConfidenceBreakdown


class VerifiedEvidenceEntry(BaseModel):
    source_id: str = Field(min_length=1)
    relation: Literal["support", "contradict", "unrelated"]
    verdict: str = ""
    evidence_quote: str = ""
    reasoning: str = ""
    attempt_number: int = Field(default=0, ge=0)


class OrchestratedClaimResult(BaseModel):
    claim_id: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    origin_source_id: str = Field(min_length=1)
    alternate_origin_source_ids: List[str] = Field(default_factory=list)
    final_state: ClaimLifecycleState
    effective_status: Literal[
        "supported", "partially_supported", "contradicted", "unsupported", "failed"
    ]
    verifier_raw_status: Optional[str] = None
    exhaustion_reason: Optional[ExhaustionReason] = None
    supporting_sources: List[str] = Field(default_factory=list)
    contradicting_sources: List[str] = Field(default_factory=list)
    unrelated_sources: List[str] = Field(default_factory=list)
    verified_evidence: List[VerifiedEvidenceEntry] = Field(default_factory=list)
    dispatched_retries: int = Field(default=0, ge=0, le=2)
    retry_history: List[RetryResult] = Field(default_factory=list)
    confidence: ConfidenceScore
    evaluation_errors: List[Dict[str, Any]] = Field(default_factory=list)


class SubQuestionReport(BaseModel):
    sub_question_id: str = Field(min_length=1)
    question_text: str
    claim_ids: List[str] = Field(default_factory=list)
    summary: str
    overall_status: Literal[
        "supported",
        "partially_supported",
        "contradicted",
        "unsupported",
        "failed",
        "no_claims",
    ]
    average_confidence: float = Field(ge=0.0, le=1.0)
    cited_source_ids: List[str] = Field(default_factory=list)


class ClaimEvidenceEntry(BaseModel):
    claim_id: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    claim_text: str
    origin_source_id: str = Field(min_length=1)
    alternate_origin_source_ids: List[str] = Field(default_factory=list)
    effective_status: Literal[
        "supported", "partially_supported", "contradicted", "unsupported", "failed"
    ]
    final_state: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["HIGH", "MEDIUM", "LOW"]
    confidence_basis: str
    supporting_source_ids: List[str] = Field(default_factory=list)
    contradicting_source_ids: List[str] = Field(default_factory=list)
    unrelated_source_ids: List[str] = Field(default_factory=list)
    verified_evidence: List[VerifiedEvidenceEntry] = Field(default_factory=list)
    dispatched_retries: int = Field(default=0, ge=0)
    exhaustion_reason: Optional[str] = None
    evaluation_error_count: int = Field(default=0, ge=0)


class SourceCitationEntry(BaseModel):
    source_id: str = Field(min_length=1)
    title: str = ""
    domain: str = ""
    url: str = ""
    published_date: Optional[str] = None
    is_independent: Optional[bool] = None
    cited_by_claims: List[str] = Field(default_factory=list)


class UnresolvedClaimEntry(BaseModel):
    claim_id: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    claim_text: str
    effective_status: str
    final_state: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["HIGH", "MEDIUM", "LOW"]
    reasons: List[str] = Field(default_factory=list)
    supporting_source_ids: List[str] = Field(default_factory=list)
    contradicting_source_ids: List[str] = Field(default_factory=list)
    evaluation_error_count: int = Field(default=0, ge=0)


class VerifiedFindingEntry(BaseModel):
    claim_id: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    question_text: str = ""
    claim_text: str
    effective_status: Literal["supported", "partially_supported"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["HIGH", "MEDIUM", "LOW"]
    supporting_source_ids: List[str] = Field(default_factory=list)
    supporting_citations: List[str] = Field(default_factory=list)


class UnansweredQuestionEntry(BaseModel):
    sub_question_id: str = Field(min_length=1)
    question_text: str = ""
    category: Literal["no_evidence_retrieved", "insufficient_evidence"]
    overall_status: str
    reason: str
    unsupported_claim_ids: List[str] = Field(default_factory=list)
    contradicted_claim_ids: List[str] = Field(default_factory=list)
    failed_claim_ids: List[str] = Field(default_factory=list)


class SynthesizedReport(BaseModel):
    original_query: str
    direct_answer: str = ""
    executive_summary: str
    overall_confidence: float = Field(ge=0.0, le=1.0)
    overall_confidence_label: Literal["HIGH", "MEDIUM", "LOW"]
    sub_question_reports: List[SubQuestionReport] = Field(default_factory=list)
    unresolved_conflicts: List[str] = Field(default_factory=list)
    cited_source_ids: List[str] = Field(default_factory=list)
    synthesis_mode: Literal["qwen", "deterministic_fallback", "mock"]
    limitations: List[str] = Field(default_factory=list)
    overall_verification_outcome: Dict[str, Any] = Field(default_factory=dict)
    verified_findings: List[VerifiedFindingEntry] = Field(default_factory=list)
    unanswered_questions: List[UnansweredQuestionEntry] = Field(default_factory=list)
    key_findings: List[str] = Field(default_factory=list)
    claim_evidence: List[ClaimEvidenceEntry] = Field(default_factory=list)
    source_citations: List[SourceCitationEntry] = Field(default_factory=list)
    confidence_assessment: Dict[str, Any] = Field(default_factory=dict)
    unresolved_claims: List[UnresolvedClaimEntry] = Field(default_factory=list)
    formatted_report: str = ""


class OrchestrationRunResult(BaseModel):
    status: Literal["completed", "validation_failed"]
    mode: str
    original_query: str
    validation: Dict[str, Any]
    total_sources: int = Field(default=0, ge=0)
    independent_sources_count: int = Field(default=0, ge=0)
    independent_source_ids: List[str] = Field(default_factory=list)
    claims: List[OrchestratedClaimResult] = Field(default_factory=list)
    transition_log: List[StateTransitionRecord] = Field(default_factory=list)
    unresolved_retry_queue: List[Dict[str, Any]] = Field(default_factory=list)
    synthesized_report: Optional[SynthesizedReport] = None
    summary: Dict[str, Any] = Field(default_factory=dict)
    sub_questions: List[Dict[str, Any]] = Field(default_factory=list)
    sources_metadata: List[Dict[str, Any]] = Field(default_factory=list)
    extracted_claims_metadata: List[Dict[str, Any]] = Field(default_factory=list)
    models_used: Dict[str, Any] = Field(default_factory=dict)
