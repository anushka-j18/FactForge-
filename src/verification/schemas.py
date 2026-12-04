from __future__ import annotations
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ClaimComponentAnalysis(BaseModel):
    component_text: str
    status: Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]
    reason: str


class VerificationResult(BaseModel):
    claim_id: str
    claim_text: str
    source_id: str
    source_validation_status: str
    verdict: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE", "PARTIALLY_SUPPORTED"]
    reasoning: str
    evidence_quote: str = ""
    claim_components: List[ClaimComponentAnalysis] = Field(default_factory=list)
    hallucination_risk: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    hallucination_reasons: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    verification_status: str = "pending"


class ConflictRecord(BaseModel):
    claim_id: str
    claim_text: str
    supporting_sources: List[str] = Field(default_factory=list)
    contradicting_sources: List[str] = Field(default_factory=list)
    reason: Literal["contradiction", "hallucination"] = "contradiction"
    retry_action: str = "fetch_tie_breaker"