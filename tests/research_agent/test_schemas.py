"""Unit tests for Research Agent Pydantic Schemas."""

import json
from pathlib import Path
import pytest
from pydantic import ValidationError
from src.research_agent.schemas import Source, Claim, SubQuestion, ResearchAgentOutput


def test_source_model_valid():
    src = Source(
        source_id="SRC-001",
        url="https://www.postgresql.org/docs/16/release-16.html",
        domain="postgresql.org",
        title="PostgreSQL 16 Release Notes",
        published_date="2023-09-14",
        raw_text="PostgreSQL 16 adds active active logical replication capabilities.",
        fetched_at="2026-09-26T04:00:00Z",
        is_independent=True
    )
    assert src.source_id == "SRC-001"
    assert src.domain == "postgresql.org"
    assert "logical replication" in src.raw_text
    assert src.is_independent is True


def test_claim_model_valid():
    claim = Claim(
        claim_id="CLM-001",
        sub_question_id="SUB-001",
        source_id="SRC-001",
        claim_text="PostgreSQL 16 supports bidirectional logical replication.",
        exact_quote="adds active active logical replication capabilities",
        confidence_at_retrieval=0.95
    )
    assert claim.claim_id == "CLM-001"
    assert claim.source_id == "SRC-001"
    assert claim.confidence_at_retrieval == 0.95


def test_claim_model_invalid_confidence():
    with pytest.raises(ValidationError):
        Claim(
            claim_id="CLM-001",
            sub_question_id="SUB-001",
            source_id="SRC-001",
            claim_text="Invalid claim",
            exact_quote="some quote",
            confidence_at_retrieval=1.5
        )


def test_load_mock_fixture():
    fixture_path = (
        Path(__file__).resolve().parents[2]
        / "test_data"
        / "sample_postgres_mongo.json"
    )
    assert fixture_path.exists(), f"Mock fixture not found at {fixture_path}"

    with open(fixture_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    output = ResearchAgentOutput.model_validate(data)
    assert output.original_query == "Is PostgreSQL or MongoDB better for a scalable SaaS application?"
    assert len(output.sub_questions) == 3
    assert len(output.sources) == 3
    assert len(output.extracted_claims) == 3
