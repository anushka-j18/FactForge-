"""Offline regression tests for ResearchAgent, Scraper, SearchEngine, and Ollama hardening."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import httpx
import pytest

from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.base import BaseLLMClient
from src.research_agent.llm.local_ollama import OllamaClient
from src.research_agent.schemas import Source
from src.research_agent.scraper import ContentScraper
from src.research_agent.search_engine import DuckDuckGoSearcher


def _make_mock_httpx_client(responses: List[Any], call_log: List[str]):
    class _MockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> Any:
            call_log.append(f"GET {url}")
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        def post(self, url: str, json: Any = None) -> Any:
            call_log.append(f"POST {url}")
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    return _MockClient


def _http_response(status_code: int, text: str = "", json_data: Any = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


def test_scraper_permanently_caches_404_and_410_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []
    responses = [
        _http_response(404, "Not Found"),
        _http_response(410, "Gone"),
    ]
    monkeypatch.setattr("src.research_agent.scraper.httpx.Client", _make_mock_httpx_client(responses, calls))

    scraper = ContentScraper(max_transient_retries=2)
    url_404 = "https://vitbhopal.ac.in/missing-page"
    url_410 = "https://vitbhopal.ac.in/removed-page"

    assert scraper.scrape_url(url_404) == (None, None, None)
    assert scraper.scrape_url(url_404 + "/") == (None, None, None)
    assert scraper.is_url_unavailable(url_404) is True

    assert scraper.scrape_url(url_410) == (None, None, None)
    assert scraper.scrape_url(url_410 + "#top") == (None, None, None)
    assert scraper.is_url_unavailable(url_410) is True

    # Each permanently unavailable URL was requested only once over HTTP
    assert calls == [f"GET {url_404}", f"GET {url_410}"]


def test_scraper_retries_transient_errors_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []
    long_html = (
        "<html><head><title>PG Benchmarks</title></head><body><article>"
        "<p>PostgreSQL 16 delivers strong OLTP throughput and reliable MVCC snapshot isolation across concurrent sessions in production environments.</p>"
        "</article></body></html>"
    )
    responses = [
        httpx.ReadTimeout("timed out"),
        _http_response(503, "Service Unavailable"),
        _http_response(200, long_html),
    ]
    monkeypatch.setattr("src.research_agent.scraper.httpx.Client", _make_mock_httpx_client(responses, calls))
    monkeypatch.setattr("src.research_agent.scraper.time.sleep", lambda _s: None)

    scraper = ContentScraper(max_transient_retries=2)
    url = "https://example.org/flaky-but-alive"

    # First call: attempt 1 times out, attempt 2 hits 503 -> returns (None, None, None), NOT permanently banned
    assert scraper.scrape_url(url) == (None, None, None)
    assert scraper.is_url_unavailable(url) is False

    # Second call: succeeds with 200 and parses clean body
    title, raw_text, _ = scraper.scrape_url(url)
    assert title == "PG Benchmarks"
    assert raw_text is not None and "PostgreSQL 16 delivers strong OLTP throughput" in raw_text
    assert len(calls) == 3


def test_search_cache_respects_max_results_and_uses_backup_after_404(monkeypatch: pytest.MonkeyPatch) -> None:
    search_calls: List[Tuple[str, int]] = []

    class _FakeDDGS:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def text(self, query: str, max_results: int = 10):
            search_calls.append((query, max_results))
            pool = [
                {"href": "https://a.example.org/404", "title": "Broken"},
                {"href": "https://b.example.org/valid", "title": "Valid Backup"},
                {"href": "https://c.example.org/extra", "title": "Extra"},
            ]
            return pool[:max_results]

    monkeypatch.setattr("src.research_agent.search_engine.DDGS", _FakeDDGS)

    scraper_calls: List[str] = []
    valid_html = (
        "<html><head><title>Valid Backup</title></head><body><article>"
        "<p>PostgreSQL enforces ACID compliance through write-ahead logging and strict MVCC concurrency semantics across transactional tables.</p>"
        "</article></body></html>"
    )
    responses = [
        _http_response(404, "Not Found"),
        _http_response(200, valid_html),
    ]
    monkeypatch.setattr("src.research_agent.scraper.httpx.Client", _make_mock_httpx_client(responses, scraper_calls))

    searcher = DuckDuckGoSearcher(search_retries=2)
    # 1. Request max_results=1 (returns 1 item == cap -> not exhausted), then max_results=3 (must NOT truncate to 1)
    first = searcher.search_query("postgresql acid", max_results=1)
    assert len(first) == 1
    second = searcher.search_query("postgresql acid", max_results=3)
    assert len(second) == 3
    third = searcher.search_query("postgresql acid", max_results=2)
    assert len(third) == 2
    assert len(search_calls) == 2  # third call served from cache without hitting DDG again

    # 2. search_and_scrape with n=1: first result is 404, falls back to backup candidate 2
    sources = searcher.search_and_scrape("PostgreSQL ACID compliance", n=1)
    assert len(sources) == 1
    assert sources[0].url == "https://b.example.org/valid"
    assert searcher.scraper.is_url_unavailable("https://a.example.org/404") is True


def test_ollama_validate_ready_and_json_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    state: Dict[str, Any] = {"tags": [], "generate": []}

    class _RoutedClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> Any:
            return _http_response(200, json_data={"models": state["tags"]})

        def post(self, url: str, json: Any = None) -> Any:
            item = state["generate"].pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    monkeypatch.setattr("src.research_agent.llm.local_ollama.httpx.Client", _RoutedClient)

    client = OllamaClient(model="factforge-model")
    ok_empty, reason_empty = client.validate_ready()
    assert ok_empty is False
    assert "no models" in reason_empty.lower()

    state["tags"] = [{"name": "factforge-model:latest"}]
    state["generate"] = [
        _http_response(200, json_data={"response": 'Here is JSON:\n```json\n{"sub_questions": ["Q1"]}\n```'}),
        _http_response(200, json_data={"response": "not json at all"}),
    ]

    ok_ready, _ = client.validate_ready()
    assert ok_ready is True
    assert client.generate_json("decompose") == {"sub_questions": ["Q1"]}

    with pytest.raises(ValueError):
        client.generate_json("bad output")


def test_research_agent_require_live_llm_and_failure_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.research_agent.llm.local_ollama.OllamaClient.validate_ready",
        lambda self, require_exact_model=False: (False, "Ollama offline"),
    )
    with pytest.raises(RuntimeError, match="Live ResearchAgent cannot run without Ollama"):
        ResearchAgent(require_live_llm=True)

    class _FailingLLM(BaseLLMClient):
        def is_available(self) -> bool:
            return True

        def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
            if "Decompose" in prompt:
                raise ValueError("Ollama JSON malformed during decompose")
            if "claims" in prompt.lower() or "Extract" in prompt:
                raise RuntimeError("Ollama timed out during extract")
            return {}

    fake_source = Source(
        source_id="SRC-001",
        url="https://docs.example.org/pg",
        domain="docs.example.org",
        title="PG Docs",
        raw_text="PostgreSQL 16 provides robust ACID compliance and concurrent indexing capabilities for applications.",
    )
    fake_searcher = DuckDuckGoSearcher()
    fake_searcher.search_and_scrape = lambda sub_question, n=2, start_index=1: [fake_source]  # type: ignore[method-assign]

    agent = ResearchAgent(llm_client=_FailingLLM(), searcher=fake_searcher)
    output = agent.run("Compare PostgreSQL concurrency and indexing performance?")

    assert output.metadata["decomposition_fallback_used"] is True
    assert "malformed" in (output.metadata["decomposition_error"] or "")
    assert output.metadata["extraction_error_count"] == 1
    assert output.metadata["extraction_errors"][0]["source_id"] == "SRC-001"
