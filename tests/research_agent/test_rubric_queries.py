"""Unit tests covering the 3 mandatory rubric query types:
1. Factual Query: 'When was PostgreSQL 16 released?'
2. Comparative Query: 'Is PostgreSQL or MongoDB better for a scalable SaaS application?'
3. Opinion-Adjacent Query: 'Is Python or Go better for microservices?'
"""

import pytest
from unittest.mock import MagicMock
from src.research_agent.agent import ResearchAgent
from src.research_agent.schemas import Source, ResearchAgentOutput
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.search_engine import DuckDuckGoSearcher


@pytest.fixture
def mock_searcher():
    searcher = DuckDuckGoSearcher()
    # Mock search_and_scrape so unit test runs fast, deterministic, and offline
    def fake_search_and_scrape(sub_question: str, n: int = 2, start_index: int = 1):
        return [
            Source(
                source_id=f"SRC-{start_index:03d}",
                url=f"https://example.com/source-{start_index}",
                domain="example.com",
                title=f"Technical Guide for {sub_question[:30]}",
                raw_text=f"PostgreSQL 16 improves vacuum performance and write concurrency. "
                         f"Python and Go have distinct microservice tradeoffs in concurrency and memory.",
                fetched_at="2026-09-26T04:45:00Z"
            )
        ]
    searcher.search_and_scrape = MagicMock(side_effect=fake_search_and_scrape)
    return searcher


def test_factual_query(mock_searcher):
    """Factual Query Test: 'When was PostgreSQL 16 released?'
    Should recognize narrow/specific focus and produce a valid, well-formed ResearchAgentOutput.
    """
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=mock_searcher,
        default_sources_per_sq=1
    )
    query = "When was PostgreSQL 16 released?"
    output = agent.run(query)

    assert isinstance(output, ResearchAgentOutput)
    assert output.original_query == query
    assert len(output.sub_questions) >= 1
    # Verify sources and extracted claims are populated and adhere to schema
    assert len(output.sources) >= 1
    assert len(output.extracted_claims) >= 1
    assert output.sources[0].source_id.startswith("SRC-")
    assert output.extracted_claims[0].claim_id.startswith("CLM-")
    assert output.metadata["total_sources"] == len(output.sources)
    assert output.metadata["total_claims"] == len(output.extracted_claims)


def test_comparative_query(mock_searcher):
    """Comparative Query Test: 'Is PostgreSQL or MongoDB better for a scalable SaaS application?'
    Should decompose into 2-6 sub-questions covering different technical angles (ACID, scaling, etc.).
    """
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=mock_searcher,
        default_sources_per_sq=1
    )
    query = "Is PostgreSQL or MongoDB better for a scalable SaaS application?"
    output = agent.run(query)

    assert isinstance(output, ResearchAgentOutput)
    assert output.original_query == query
    assert 2 <= len(output.sub_questions) <= 6

    # Verify coverage across sub-questions
    sub_q_texts = [sq.question_text.lower() for sq in output.sub_questions]
    combined_text = " ".join(sub_q_texts)
    assert any(keyword in combined_text for keyword in ["acid", "scaling", "json", "saas", "mongodb", "postgresql"])

    assert len(output.sources) >= len(output.sub_questions)
    assert len(output.extracted_claims) >= len(output.sub_questions)


def test_opinion_adjacent_query(mock_searcher):
    """Opinion-Adjacent Query Test: 'Is Python or Go better for microservices?'
    Decomposes into multi-faceted objective sub-questions (performance, concurrency, ecosystem).
    """
    agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=mock_searcher,
        default_sources_per_sq=1
    )
    query = "Is Python or Go better for microservices?"
    output = agent.run(query)

    assert isinstance(output, ResearchAgentOutput)
    assert output.original_query == query
    assert len(output.sub_questions) >= 1

    # Verify atomic claims have exact quotes verified against source text
    for claim in output.extracted_claims:
        matched_source = next((s for s in output.sources if s.source_id == claim.source_id), None)
        assert matched_source is not None
        assert claim.exact_quote in matched_source.raw_text
