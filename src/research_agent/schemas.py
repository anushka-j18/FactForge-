"""Pydantic v2 Schemas for FactForge Research & Retrieval Agent (Member 1 - Jhalak).

These schemas define the strict data contracts shared across the team:
- Member 1 (Jhalak): Produces Source and Claim objects.
- Member 2 (Sanjana): Consumes Source and Claim objects for NLI and entailment.
- Member 3 (Anushka): Manages claim lifecycle and re-research triggering.
- Member 4 (Shwaas): Stores these records in PostgreSQL / Supabase.
"""

from __future__ import annotations
from typing import List, Optional, Literal
from datetime import datetime, timezone
from pydantic import BaseModel, Field


class Source(BaseModel):
    """Represents a single verified web document retrieved by the Research Agent.

    Matches FactForge specification (Page 4):
    - source_id: Unique identifier (e.g., 'SRC-001')
    - url: Full webpage URL
    - domain: Root domain (e.g., 'postgresql.org')
    - title: Page title
    - published_date: Extracted date or None
    - raw_text: Clean article body text (stripped of HTML/boilerplate)
    - fetched_at: ISO timestamp of retrieval
    """
    source_id: str = Field(description="Unique source ID e.g. SRC-001")
    url: str = Field(description="Full webpage URL")
    domain: str = Field(description="Root domain name, e.g. postgresql.org")
    title: str = Field(default="", description="Webpage or document title")
    published_date: Optional[str] = Field(default=None, description="Publication date if available")
    raw_text: str = Field(description="Clean extracted body text without boilerplate")
    fetched_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 retrieval timestamp"
    )
    is_independent: bool = Field(
        default=True,
        description="Whether this source is considered distinct (used by Sanjana's anti-syndication filter)"
    )
    sub_question_id: Optional[str] = Field(
        default=None,
        description="ID of the sub-question that retrieved this source e.g. SUB-001"
    )


class Claim(BaseModel):
    """Represents an atomic, self-contained factual proposition extracted from a Source.

    Matches FactForge specification (Page 4):
    - claim_id: Unique ID (e.g., 'CLM-001')
    - sub_question_id: Linked sub-question ID
    - source_id: Linked Source.source_id
    - claim_text: Atomic factual proposition with explicit entity names (no ambiguous pronouns)
    - exact_quote: Verbatim excerpt from Source.raw_text guaranteeing zero hallucination
    """
    claim_id: str = Field(description="Unique claim ID e.g. CLM-001")
    sub_question_id: str = Field(description="ID of the sub-question this claim answers e.g. SUB-001")
    source_id: str = Field(description="Foreign key referencing Source.source_id")
    alternate_source_ids: List[str] = Field(
        default_factory=list,
        description="Additional origin source IDs merged during claim deduplication"
    )
    claim_text: str = Field(description="Self-contained, atomic factual statement with explicit entities")
    exact_quote: str = Field(description="Verbatim excerpt from Source.raw_text proving the claim")
    confidence_at_retrieval: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Initial extraction confidence score"
    )


class SubQuestion(BaseModel):
    """A sub-question generated during query decomposition."""
    sub_question_id: str = Field(description="Unique ID e.g. SUB-001")
    question_text: str = Field(description="Specific angle/facet question")
    search_queries_used: List[str] = Field(
        default_factory=list,
        description="Search query strings executed for this sub-question"
    )


class ResearchAgentOutput(BaseModel):
    """Complete output payload emitted by the Research Agent for downstream consumption."""
    original_query: str
    attempt_number: int = Field(default=1, description="1 for initial, 2-3 for re-research loops")
    is_re_research: bool = False
    sub_questions: List[SubQuestion] = Field(default_factory=list)
    sources: List[Source] = Field(default_factory=list)
    extracted_claims: List[Claim] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
