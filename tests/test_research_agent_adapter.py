from __future__ import annotations

from typing import List
from unittest.mock import MagicMock

import httpx
import pytest

from src.orchestration import (
    ResearchAgentProvider,
    ResearchProvider,
    ResearchProviderInput,
    ResearchProviderOutput,
    RetryReason,
)
from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.schemas import Source
from src.research_agent.search_engine import DuckDuckGoSearcher


def _make_source(
    source_id: str,
    url: str,
    raw_text: str,
    domain: str = "benchmarks.io",
    title: str = "PostgreSQL Concurrency Benchmarks",
    published_date: str | None = "2026-06-01",
    fetched_at: str = "2026-09-26T04:45:00Z",
    is_independent: bool = True,
    sub_question_id: str | None = "SUB-001",
) -> Source:
    return Source(
        source_id=source_id,
        url=url,
        domain=domain,
        title=title,
        published_date=published_date,
        raw_text=raw_text,
        fetched_at=fetched_at,
        is_independent=is_independent,
        sub_question_id=sub_question_id,
    )


def _make_agent_with_sources(sources: List[Source]) -> tuple[ResearchAgent, MagicMock]:
    mock_searcher = MagicMock(spec=DuckDuckGoSearcher)
    mock_searcher.clean_search_query.side_effect = lambda q: q
    mock_searcher.search_and_scrape.return_value = sources
    agent = ResearchAgent(llm_client=MockLLMClient(), searcher=mock_searcher)
    return agent, mock_searcher


def _make_request(
    *,
    claim_id: str = "CLM-001",
    reason: RetryReason = RetryReason.CONTRADICTION,
    attempt_number: int = 1,
    existing_source_ids: List[str] | None = None,
    existing_urls: List[str] | None = None,
) -> ResearchProviderInput:
    return ResearchProviderInput(
        original_query="Is PostgreSQL or MongoDB better for SaaS?",
        claim_id=claim_id,
        claim_text="PostgreSQL 16 improves vacuum performance and write concurrency.",
        sub_question_id="SUB-001",
        question_text="How does PostgreSQL 16 handle concurrent writes?",
        reason=reason,
        attempt_number=attempt_number,
        existing_source_ids=existing_source_ids if existing_source_ids is not None else ["SRC-001"],
        existing_urls=existing_urls if existing_urls is not None else ["https://postgresql.org/docs/16/wal"],
        supporting_sources=["SRC-001"],
        contradicting_sources=[],
    )


def test_conforms_to_research_provider_protocol():
    agent, _ = _make_agent_with_sources([])
    provider = ResearchAgentProvider(research_agent=agent)
    assert isinstance(provider, ResearchProvider)
    assert provider.name == "research_agent_provider"


def test_successful_tie_breaker_retrieval_for_contradiction_and_hallucination():
    src_con = _make_source(
        "SRC-900",
        "https://vldb.org/pg16-bench",
        "PostgreSQL 16 improves vacuum performance and write concurrency across multi-tenant benchmarks.",
        domain="vldb.org",
    )
    agent_con, searcher_con = _make_agent_with_sources([src_con])
    provider_con = ResearchAgentProvider(research_agent=agent_con)

    out_con = provider_con.fetch_tie_breaker(
        _make_request(reason=RetryReason.CONTRADICTION, attempt_number=1)
    )
    assert isinstance(out_con, ResearchProviderOutput)
    assert len(out_con.sources) == 1
    assert out_con.sources[0]["source_id"] == "SRC-900"
    assert "benchmark evidence" in searcher_con.search_and_scrape.call_args.kwargs["sub_question"]
    assert searcher_con.search_and_scrape.call_args.kwargs["n"] == 2

    src_hal = _make_source(
        "SRC-901",
        "https://ietf.org/pg16-guide",
        "PostgreSQL 16 provides improved vacuum freezing concurrency and reduced index bloat.",
        domain="ietf.org",
    )
    agent_hal, searcher_hal = _make_agent_with_sources([src_hal])
    provider_hal = ResearchAgentProvider(research_agent=agent_hal)

    out_hal = provider_hal.fetch_tie_breaker(
        _make_request(reason=RetryReason.HALLUCINATION, attempt_number=1)
    )
    assert len(out_hal.sources) == 1
    assert "guide documentation" in searcher_hal.search_and_scrape.call_args.kwargs["sub_question"]
    assert searcher_hal.search_and_scrape.call_args.kwargs["n"] == 3


def test_stateless_claim_reconstruction_preserves_ids_and_does_not_leak_reconstructed_claim():
    # Fresh agent whose claim_registry has NOT been populated by agent.run()
    src_new = _make_source(
        "SRC-900",
        "https://acm.org/pg-study",
        "Independent benchmark results show PostgreSQL 16 improves write concurrency.",
        domain="acm.org",
    )
    agent, _ = _make_agent_with_sources([src_new])
    assert agent.re_research_handler.claim_registry == {}

    provider = ResearchAgentProvider(research_agent=agent)
    req = _make_request(claim_id="CLM-STATELESS", existing_source_ids=["SRC-001"])
    out = provider.fetch_tie_breaker(req)

    assert len(out.sources) == 1
    assert out.sources[0]["sub_question_id"] == "SUB-001"
    # Ensure reconstructed CLM-STATELESS itself is not returned as newly extracted verified evidence
    assert all(c["claim_id"] != "CLM-STATELESS" for c in out.extracted_claims)
    assert all(c["sub_question_id"] == "SUB-001" for c in out.extracted_claims)


def test_duplicate_url_filtering_with_trailing_slash_and_fragment_normalization():
    dup_slash = _make_source(
        "SRC-900",
        "HTTPS://PostgreSQL.ORG/docs/16/wal/",
        "Duplicate passage with trailing slash and uppercase host.",
    )
    dup_fragment = _make_source(
        "SRC-901",
        "https://postgresql.org/docs/16/wal#section-3",
        "Duplicate passage with URL fragment.",
    )
    fresh_src = _make_source(
        "SRC-902",
        "https://postgresql.org/docs/16/vacuum-new#overview",
        "PostgreSQL 16 vacuum optimizations reduce lock contention significantly.",
        domain="postgresql.org",
    )
    agent, _ = _make_agent_with_sources([dup_slash, dup_fragment, fresh_src])
    provider = ResearchAgentProvider(research_agent=agent)

    req = _make_request(
        existing_urls=["https://postgresql.org/docs/16/wal"],
        existing_source_ids=["SRC-001"],
    )
    out = provider.fetch_tie_breaker(req)

    assert [s["url"] for s in out.sources] == [
        "https://postgresql.org/docs/16/vacuum-new#overview"
    ]
    assert "filtered 2 duplicate URL(s)" in out.notes


def test_all_duplicates_filtered_reports_clear_note():
    dup_src = _make_source(
        "SRC-900",
        "https://postgresql.org/docs/16/wal/#top",
        "Already evaluated page.",
    )
    agent, _ = _make_agent_with_sources([dup_src])
    provider = ResearchAgentProvider(research_agent=agent)

    out = provider.fetch_tie_breaker(
        _make_request(existing_urls=["https://postgresql.org/docs/16/wal"])
    )

    assert out.sources == []
    assert out.extracted_claims == []
    assert "matched existing URLs and were filtered as duplicates" in out.notes


def test_source_id_collision_remapping_keeps_claims_linked():
    colliding_1 = _make_source(
        "SRC-001",
        "https://new-site-1.org/pg",
        "PostgreSQL 16 improves vacuum freezing and write throughput.",
        domain="new-site-1.org",
    )
    colliding_2 = _make_source(
        "SRC-R1-001",
        "https://new-site-2.org/pg",
        "PostgreSQL 16 reduces index bloat under concurrent writes.",
        domain="new-site-2.org",
    )
    agent, _ = _make_agent_with_sources([colliding_1, colliding_2])
    provider = ResearchAgentProvider(research_agent=agent)

    req = _make_request(
        attempt_number=1,
        existing_source_ids=["SRC-001", "SRC-R1-001"],
    )
    out = provider.fetch_tie_breaker(req)

    returned_ids = [s["source_id"] for s in out.sources]
    assert len(returned_ids) == 2
    assert "SRC-001" not in returned_ids
    assert "SRC-R1-001" not in returned_ids
    assert returned_ids == ["SRC-R1-002", "SRC-R1-003"]
    assert all(c["source_id"] in set(returned_ids) for c in out.extracted_claims)


def test_empty_results_and_metadata_preservation():
    rich_src = _make_source(
        "SRC-950",
        "https://ieee.org/paper-16",
        "PostgreSQL 16 improves vacuum performance and write concurrency in OLTP systems.",
        domain="ieee.org",
        title="IEEE Database Paper",
        published_date="2025-11-10",
        fetched_at="2026-12-04T10:00:00Z",
        is_independent=True,
        sub_question_id="SUB-001",
    )
    agent_rich, _ = _make_agent_with_sources([rich_src])
    out_rich = ResearchAgentProvider(research_agent=agent_rich).fetch_tie_breaker(
        _make_request()
    )
    assert out_rich.sources[0]["domain"] == "ieee.org"
    assert out_rich.sources[0]["title"] == "IEEE Database Paper"
    assert out_rich.sources[0]["published_date"] == "2025-11-10"
    assert out_rich.sources[0]["fetched_at"] == "2026-12-04T10:00:00Z"
    assert out_rich.sources[0]["is_independent"] is True
    assert out_rich.sources[0]["sub_question_id"] == "SUB-001"

    agent_empty, _ = _make_agent_with_sources([])
    out_empty = ResearchAgentProvider(research_agent=agent_empty).fetch_tie_breaker(
        _make_request()
    )
    assert out_empty.sources == []
    assert out_empty.extracted_claims == []
    assert "No new sources were found" in out_empty.notes


def test_research_network_failure_returns_graceful_output_but_programming_errors_propagate():
    agent_net, _ = _make_agent_with_sources([])
    agent_net.re_research_output = MagicMock(  # type: ignore[method-assign]
        side_effect=httpx.ConnectError("DuckDuckGo unreachable")
    )
    provider_net = ResearchAgentProvider(research_agent=agent_net)
    out = provider_net.fetch_tie_breaker(_make_request())

    assert isinstance(out, ResearchProviderOutput)
    assert out.sources == []
    assert out.provider_name == "research_agent_provider"
    assert "Research retrieval failed (ConnectError)" in out.notes

    # Unexpected programming errors must NOT be silently swallowed
    agent_bug, _ = _make_agent_with_sources([])
    agent_bug.re_research_output = MagicMock(  # type: ignore[method-assign]
        side_effect=TypeError("Unexpected internal type mismatch")
    )
    provider_bug = ResearchAgentProvider(research_agent=agent_bug)
    with pytest.raises(TypeError):
        provider_bug.fetch_tie_breaker(_make_request())
