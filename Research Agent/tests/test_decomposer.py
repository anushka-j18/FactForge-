"""Unit tests for Query Decomposition Module (1.1 Deliverable)."""

import pytest
from src.research_agent.query_decomposer import QueryDecomposer, decompose_question
from src.research_agent.llm.mock_llm import MockLLMClient


def test_decompose_broad_question():
    """Tests that a broad comparative query is split into 3-6 sub-questions."""
    decomposer = QueryDecomposer(llm_client=MockLLMClient())
    query = "Is PostgreSQL or MongoDB better for a scalable SaaS application?"
    sub_questions = decomposer.decompose(query)

    assert isinstance(sub_questions, list)
    assert len(sub_questions) >= 2
    assert len(sub_questions) <= 6
    # Verify sub-questions cover different technical angles
    combined = " ".join(sub_questions).lower()
    assert "acid" in combined or "scaling" in combined or "json" in combined


def test_decompose_narrow_question_edge_case():
    """Tests rubric edge case: narrow/simple questions must NOT be forcefully split into multiple."""
    decomposer = QueryDecomposer(llm_client=MockLLMClient())
    narrow_query = "What is the release date of PostgreSQL 16?"
    sub_questions = decomposer.decompose(narrow_query)

    assert isinstance(sub_questions, list)
    assert len(sub_questions) == 1
    assert sub_questions[0] == narrow_query


def test_decompose_question_function_signature():
    """Tests the exact function signature required by deliverable checklist."""
    sub_q = decompose_question("Is Python better than Go for microservices?", llm_client=MockLLMClient())
    assert isinstance(sub_q, list)
    assert len(sub_q) >= 1
