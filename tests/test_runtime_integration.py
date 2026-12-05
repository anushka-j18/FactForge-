"""Phase 2B runtime integration tests for FactForgePipeline.run_from_query and main.py CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest

import main as cli_main
from src.orchestration.schemas import OrchestrationRunResult
from src.pipeline import FactForgePipeline, MockQwenModel
from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.base import BaseLLMClient
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.mock_searcher import OfflineFixtureSearcher
from src.research_agent.schemas import Source
from src.research_agent.search_engine import DuckDuckGoSearcher


def _make_source(
    source_id: str,
    url: str,
    domain: str,
    title: str,
    raw_text: str,
    sub_question_id: Optional[str] = None,
) -> Source:
    return Source(
        source_id=source_id,
        url=url,
        domain=domain,
        title=title,
        raw_text=raw_text,
        published_date="2025-02-01",
        is_independent=True,
        sub_question_id=sub_question_id,
    )


class FakeSearcher:
    """Deterministic offline replacement for DuckDuckGoSearcher."""

    def __init__(self, responses_by_call: Optional[List[List[Source]]] = None) -> None:
        self.responses_by_call = list(responses_by_call or [])
        self.calls: List[Dict[str, Any]] = []

    def clean_search_query(self, query: str) -> str:
        return query.strip()

    def search_and_scrape(
        self,
        sub_question: str,
        n: int = 5,
        start_index: int = 1,
        sub_question_id: Optional[str] = None,
    ) -> List[Source]:
        call_idx = len(self.calls)
        self.calls.append(
            {
                "sub_question": sub_question,
                "n": n,
                "start_index": start_index,
                "sub_question_id": sub_question_id,
            }
        )
        if call_idx < len(self.responses_by_call):
            raw_sources = self.responses_by_call[call_idx]
        elif self.responses_by_call:
            raw_sources = self.responses_by_call[-1]
        else:
            raw_sources = []

        cloned: List[Source] = []
        for idx, src in enumerate(raw_sources):
            cloned.append(
                src.model_copy(
                    update={
                        "source_id": f"SRC-{start_index + idx:03d}",
                        "sub_question_id": sub_question_id or src.sub_question_id,
                    }
                )
            )
        return cloned


class FakeLiveLLMClient(BaseLLMClient):
    """Non-MockLLMClient deterministic client used to verify live-mode tracking."""

    def is_available(self) -> bool:
        return True

    def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        return MockLLMClient().generate_json(prompt, system_prompt=system_prompt)


@pytest.fixture(scope="module")
def shared_mock_pipeline() -> FactForgePipeline:
    return FactForgePipeline.from_config(use_mock=True)


@pytest.fixture(autouse=True)
def reset_shared_pipeline(shared_mock_pipeline: FactForgePipeline) -> None:
    shared_mock_pipeline.verifier.qwen = MockQwenModel()
    shared_mock_pipeline.mode = "mock"


def _default_postgres_sources() -> List[List[Source]]:
    return [
        [
            _make_source(
                source_id="SRC-001",
                url="https://www.postgresql.org/docs/current/mvcc.html",
                domain="postgresql.org",
                title="PostgreSQL MVCC and ACID Guarantees",
                raw_text=(
                    "PostgreSQL provides full ACID transaction guarantees across multi-tenant schemas. "
                    "PostgreSQL supports concurrent readers without blocking writers through MVCC."
                ),
            ),
            _make_source(
                source_id="SRC-002",
                url="https://docs.mongodb.com/manual/core/transactions/",
                domain="mongodb.com",
                title="MongoDB Multi-Document Transactions",
                raw_text=(
                    "MongoDB supports multi-document ACID transactions on replica sets and sharded clusters. "
                    "MongoDB offers horizontal sharding out of the box for high-throughput write workloads."
                ),
            ),
        ],
        [
            _make_source(
                source_id="SRC-003",
                url="https://cloud.google.com/architecture/postgres-vs-mongo-scale",
                domain="cloud.google.com",
                title="Scaling PostgreSQL vs MongoDB",
                raw_text=(
                    "PostgreSQL handles relational joins and strict foreign key constraints cleanly. "
                    "MongoDB scales horizontally across shards with built-in shard key routing."
                ),
            ),
        ],
        [
            _make_source(
                source_id="SRC-004",
                url="https://www.enterprisedb.com/blog/jsonb-postgresql-performance",
                domain="enterprisedb.com",
                title="PostgreSQL JSONB vs Document Stores",
                raw_text=(
                    "PostgreSQL provides JSONB binary storage with GIN indexes for semi-structured documents. "
                    "MongoDB stores BSON documents natively with dynamic schemas per collection."
                ),
            ),
        ],
    ]


def test_run_from_query_end_to_end_pipeline(shared_mock_pipeline: FactForgePipeline) -> None:
    searcher = FakeSearcher(_default_postgres_sources())
    agent = ResearchAgent(llm_client=MockLLMClient(), searcher=searcher)

    result = shared_mock_pipeline.run_from_query(
        "Is PostgreSQL or MongoDB better?",
        research_agent=agent,
        use_mock=True,
    )

    assert isinstance(result, OrchestrationRunResult)
    assert result.status == "completed"
    assert result.original_query == "Is PostgreSQL or MongoDB better?"
    assert result.validation["is_valid"] is True
    assert result.total_sources >= 4
    assert len(result.claims) >= 3
    assert result.summary["total_claims"] == len(result.claims)
    assert len(result.transition_log) >= len(result.claims)
    assert result.synthesized_report is not None
    assert len(result.synthesized_report.executive_summary) > 0
    assert result.summary["research_mode"] == "mock (MockLLMClient)"
    assert result.summary["verification_mode"] == "mock"
    assert result.summary["is_mock_research"] is True
    assert result.summary["is_mock_verification"] is True
    assert result.summary["pipeline_completed"] is True
    assert result.summary["all_claims_terminal"] is True
    assert result.summary["all_claims_resolved"] is True
    assert result.summary["has_unresolved_contradictions"] is False
    assert result.summary["has_exhausted_retries"] is False
    assert result.summary["resolution_status"] == "resolved"
    assert result.summary["verification_succeeded"] is True
    assert result.summary["empty_retrieval"] is False


def test_run_from_query_rejects_empty_and_invalid_args(shared_mock_pipeline: FactForgePipeline) -> None:
    with pytest.raises(ValueError, match="Query cannot be empty"):
        shared_mock_pipeline.run_from_query("")

    with pytest.raises(ValueError, match="Query cannot be empty"):
        shared_mock_pipeline.run_from_query("   \n\t  ")

    with pytest.raises(ValueError, match="max_retries"):
        shared_mock_pipeline.run_from_query("Valid query", max_retries=-1)

    with pytest.raises(ValueError, match="max_retries"):
        shared_mock_pipeline.run_from_query("Valid query", max_retries=3)


def test_run_from_query_use_mock_configures_qwen_and_auto_research_agent(
    shared_mock_pipeline: FactForgePipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyLiveQwen:
        def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            raise AssertionError("Should be replaced by MockQwenModel when use_mock=True")

    shared_mock_pipeline.verifier.qwen = DummyLiveQwen()
    shared_mock_pipeline.mode = "4bit"

    captured: Dict[str, Any] = {}

    original_run = ResearchAgent.run

    def spy_run(self: ResearchAgent, question: str, sources_per_sub_question: Optional[int] = None):
        captured["llm_type"] = type(self.llm)
        captured["searcher_type"] = type(self.searcher)
        return original_run(self, question, sources_per_sub_question=sources_per_sub_question)

    monkeypatch.setattr(ResearchAgent, "run", spy_run)

    result = shared_mock_pipeline.run_from_query(
        "What year was PostgreSQL released?",
        sources_per_sub_question=1,
        max_retries=0,
        use_mock=True,
    )

    assert isinstance(shared_mock_pipeline.verifier.qwen, MockQwenModel)
    assert shared_mock_pipeline.mode == "mock"
    assert captured["llm_type"] is MockLLMClient
    assert captured["searcher_type"] is OfflineFixtureSearcher
    assert result.status == "completed"
    assert result.summary["research_mode"] == "mock (MockLLMClient)"
    assert result.summary["search_mode"] == "offline_fixture (OfflineFixtureSearcher)"
    assert result.summary["verification_mode"] == "mock"
    assert result.summary["is_mock_research"] is True
    assert result.summary["is_mock_search"] is True
    assert result.summary["is_mock_verification"] is True


def test_run_from_query_forwards_injected_agent_and_records_live_research_mode(
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    searcher = FakeSearcher(
        [
            [
                _make_source(
                    source_id="SRC-001",
                    url="https://www.postgresql.org/about/history/",
                    domain="postgresql.org",
                    title="PostgreSQL History",
                    raw_text="PostgreSQL supports SQL standards and MVCC concurrency across enterprise deployments.",
                )
            ]
        ]
    )
    live_style_agent = ResearchAgent(llm_client=FakeLiveLLMClient(), searcher=searcher)

    result = shared_mock_pipeline.run_from_query(
        "What year was PostgreSQL released?",
        research_agent=live_style_agent,
        sources_per_sub_question=4,
        max_retries=0,
        use_mock=False,
    )

    assert result.status == "completed"
    assert searcher.calls[0]["n"] == 4
    assert result.summary["research_mode"].startswith("live")
    assert "FakeLiveLLMClient" in result.summary["research_mode"]
    assert result.summary["is_mock_research"] is False
    assert result.summary["verification_mode"] == "mock"
    assert result.summary["is_mock_verification"] is True
    assert "research:live" in result.mode
    assert "FakeLiveLLMClient" in result.mode
    assert result.mode.startswith("mock |")


def test_run_from_query_connects_research_agent_provider_for_retries(
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    initial_source = _make_source(
        source_id="SRC-001",
        url="https://example.org/initial-brief",
        domain="example.org",
        title="Initial Brief Note",
        raw_text="PostgreSQL supports MVCC snapshots for concurrent analytical and OLTP database sessions.",
    )
    retry_source_1 = _make_source(
        source_id="SRC-002",
        url="https://postgresql.org/docs/current/mvcc-intro.html",
        domain="postgresql.org",
        title="PostgreSQL MVCC Official Docs",
        raw_text="PostgreSQL provides multiversion concurrency control so readers never block writers.",
    )
    retry_source_2 = _make_source(
        source_id="SRC-003",
        url="https://enterprisedb.com/postgres-mvcc-deep-dive",
        domain="enterprisedb.com",
        title="EnterpriseDB MVCC Guide",
        raw_text="PostgreSQL implements MVCC snapshots cleanly across concurrent database transactions.",
    )
    searcher = FakeSearcher([[initial_source], [retry_source_1, retry_source_2]])

    class SelectiveQwen:
        """Marks initial vague source UNSUPPORTED, then SUPPORTED when official retry evidence arrives."""

        def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            if "official docs" in user_prompt.lower() or "multiversion concurrency control" in user_prompt.lower():
                return {
                    "verdict": "SUPPORTED",
                    "reasoning": "Corroborated by retrieved documentation.",
                    "evidence_quote": "PostgreSQL provides multiversion concurrency control",
                }
            if "concurrent database transactions" in user_prompt.lower():
                return {
                    "verdict": "SUPPORTED",
                    "reasoning": "Corroborated by EnterpriseDB guide.",
                    "evidence_quote": "PostgreSQL implements MVCC snapshots cleanly",
                }
            return {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "reasoning": "Initial source lacks corroborating detail.",
                "evidence_quote": "",
            }

    shared_mock_pipeline.verifier.qwen = SelectiveQwen()
    shared_mock_pipeline.mode = "4bit"

    agent = ResearchAgent(llm_client=MockLLMClient(), searcher=searcher)
    result = shared_mock_pipeline.run_from_query(
        "What year was PostgreSQL released?",
        research_agent=agent,
        max_retries=2,
        use_mock=False,
    )

    assert result.status == "completed"
    assert len(searcher.calls) >= 2
    assert result.summary["total_dispatched_retries"] >= 1
    assert result.summary["resolved_on_retry"] >= 1
    assert result.claims[0].effective_status == "supported"
    assert len(result.claims[0].supporting_sources) >= 2


def test_run_from_query_empty_sources_never_marked_successful(
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    agent = ResearchAgent(llm_client=MockLLMClient(), searcher=FakeSearcher([[]]))

    result = shared_mock_pipeline.run_from_query(
        "What year was PostgreSQL released?",
        research_agent=agent,
        use_mock=True,
    )

    assert result.status == "validation_failed"
    assert result.validation["is_valid"] is False
    assert len(result.validation["errors"]) >= 1
    assert len(result.validation["warnings"]) >= 1
    assert result.summary["empty_retrieval"] is True
    assert result.summary["pipeline_completed"] is False
    assert result.summary["all_claims_terminal"] is False
    assert result.summary["all_claims_resolved"] is False
    assert result.summary["has_unresolved_contradictions"] is False
    assert result.summary["has_exhausted_retries"] is False
    assert result.summary["resolution_status"] == "incomplete"
    assert result.summary["verification_succeeded"] is False
    assert result.synthesized_report is not None
    assert len(result.synthesized_report.limitations) >= 1
    assert "no usable sources or claims" in result.synthesized_report.executive_summary.lower()


def test_run_from_query_handles_expected_retrieval_error_and_propagates_bugs(
    shared_mock_pipeline: FactForgePipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = ResearchAgent(llm_client=MockLLMClient(), searcher=FakeSearcher([]))

    def fail_connect(*args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("DNS lookup failed")

    monkeypatch.setattr(agent, "run", fail_connect)
    result = shared_mock_pipeline.run_from_query(
        "What year was PostgreSQL released?",
        research_agent=agent,
        use_mock=True,
    )

    assert result.status == "validation_failed"
    assert result.validation["is_valid"] is False
    assert len(result.validation["errors"]) >= 1
    assert result.summary["empty_retrieval"] is True
    assert result.summary["pipeline_completed"] is False
    assert result.summary["all_claims_terminal"] is False
    assert result.summary["all_claims_resolved"] is False
    assert result.summary["has_unresolved_contradictions"] is False
    assert result.summary["has_exhausted_retries"] is False
    assert result.summary["resolution_status"] == "incomplete"
    assert result.summary["verification_succeeded"] is False
    assert "DNS lookup failed" in result.summary["research_error"]
    assert result.synthesized_report is None

    def fail_bug(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("unexpected internal programming bug")

    monkeypatch.setattr(agent, "run", fail_bug)
    with pytest.raises(TypeError, match="unexpected internal programming bug"):
        shared_mock_pipeline.run_from_query(
            "What year was PostgreSQL released?",
            research_agent=agent,
            use_mock=True,
        )


def test_cli_query_mock_json_and_output_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    monkeypatch.setattr(FactForgePipeline, "from_config", classmethod(lambda cls, **kw: shared_mock_pipeline))
    monkeypatch.setattr(
        DuckDuckGoSearcher,
        "search_and_scrape",
        lambda self, sub_question, n=5, start_index=1, sub_question_id=None: [
            _make_source(
                source_id=f"SRC-{start_index:03d}",
                url=f"https://postgresql.org/docs/cli-{start_index}",
                domain="postgresql.org",
                title="PostgreSQL CLI Integration Doc",
                raw_text=(
                    "PostgreSQL provides transactional consistency and MVCC concurrency for multi-tenant apps. "
                    "PostgreSQL supports JSONB indexing for hybrid relational and document queries."
                ),
                sub_question_id=sub_question_id,
            )
        ],
    )

    out_file = tmp_path / "cli_query_result.json"
    exit_code = cli_main.main(
        [
            "--query",
            "What year was PostgreSQL released?",
            "--mock",
            "--sources-per-subquestion",
            "1",
            "--max-retries",
            "0",
            "--report-dir",
            str(tmp_path / "reports"),
            "--json",
            "--output",
            str(out_file),
        ]
    )

    assert exit_code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["status"] == "completed"
    assert stdout_payload["summary"]["research_mode"] == "mock (MockLLMClient)"
    assert stdout_payload["summary"]["verification_mode"] == "mock"
    assert stdout_payload["synthesized_report"]["executive_summary"]


def test_cli_input_backward_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    monkeypatch.setattr(FactForgePipeline, "from_config", classmethod(lambda cls, **kw: shared_mock_pipeline))

    legacy_exit = cli_main.main(
        ["--input", "test_data/sample_postgres_mongo.json", "--mock", "--json"]
    )
    assert legacy_exit == 0
    legacy_payload = json.loads(capsys.readouterr().out)
    assert legacy_payload["status"] == "completed"
    assert "claims" in legacy_payload
    assert legacy_payload["validation"]["is_valid"] is True

    orch_exit = cli_main.main(
        [
            "--input",
            "test_data/sample_postgres_mongo.json",
            "--mock",
            "--orchestrate",
            "--report-dir",
            str(tmp_path / "reports"),
            "--json",
        ]
    )
    assert orch_exit == 0
    orch_payload = json.loads(capsys.readouterr().out)
    assert orch_payload["status"] == "completed"
    assert orch_payload["synthesized_report"] is not None


def test_cli_rejects_conflicting_and_invalid_arguments() -> None:
    with pytest.raises(SystemExit) as exc_conflict:
        cli_main.main(["--query", "Is PostgreSQL faster?", "--input", "test_data/sample_postgres_mongo.json"])
    assert exc_conflict.value.code != 0

    with pytest.raises(SystemExit) as exc_empty:
        cli_main.main(["--query", "   "])
    assert exc_empty.value.code != 0

    with pytest.raises(SystemExit) as exc_sources:
        cli_main.main(["--query", "Is PostgreSQL faster?", "--sources-per-subquestion", "0"])
    assert exc_sources.value.code != 0


def test_cli_mock_query_json_zero_network_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    monkeypatch.setattr(
        FactForgePipeline,
        "from_config",
        classmethod(lambda cls, **kw: shared_mock_pipeline),
    )

    def forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Mock mode must make zero network calls")

    monkeypatch.setattr("src.research_agent.search_engine.DDGS", forbid_network)
    monkeypatch.setattr("src.research_agent.scraper.httpx.Client", forbid_network)
    monkeypatch.setattr(DuckDuckGoSearcher, "search_query", forbid_network)

    out_file = tmp_path / "offline_cli_mock.json"
    exit_code = cli_main.main(
        [
            "--mock",
            "--query",
            "Is PostgreSQL or MongoDB better?",
            "--report-dir",
            str(tmp_path / "reports"),
            "--json",
            "--output",
            str(out_file),
        ]
    )

    assert exit_code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["status"] == "completed"
    assert stdout_payload["validation"]["is_valid"] is True
    assert stdout_payload["total_sources"] >= 4
    assert len(stdout_payload["claims"]) >= 4
    assert stdout_payload["summary"]["research_mode"] == "mock (MockLLMClient)"
    assert stdout_payload["summary"]["search_mode"] == "offline_fixture (OfflineFixtureSearcher)"
    assert stdout_payload["summary"]["verification_mode"] == "mock"
    assert stdout_payload["summary"]["is_mock_research"] is True
    assert stdout_payload["summary"]["is_mock_search"] is True
    assert stdout_payload["summary"]["is_mock_verification"] is True
    assert stdout_payload["summary"]["empty_retrieval"] is False
    assert stdout_payload["summary"]["pipeline_completed"] is True
    assert stdout_payload["summary"]["all_claims_terminal"] is True
    assert stdout_payload["summary"]["all_claims_resolved"] is False
    assert stdout_payload["summary"]["has_unresolved_contradictions"] is True
    assert stdout_payload["summary"]["has_exhausted_retries"] is True
    assert stdout_payload["summary"]["resolution_status"] == "completed_with_unresolved"
    assert stdout_payload["summary"]["verification_succeeded"] is False
    assert stdout_payload["synthesized_report"]["executive_summary"]


def test_normal_non_mock_mode_uses_real_duckduckgo_searcher(
    monkeypatch: pytest.MonkeyPatch,
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    class StubLiveQwen:
        def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            if "executive_summary" in user_prompt or "Synthesize" in user_prompt:
                return {"executive_summary": "PostgreSQL provides ACID transactions."}
            return {
                "verdict": "SUPPORTED",
                "reasoning": "Supported by PostgreSQL docs.",
                "evidence_quote": "PostgreSQL was first released under that name in 1996",
            }

    shared_mock_pipeline.verifier.qwen = StubLiveQwen()
    shared_mock_pipeline.mode = "4bit"

    observed: Dict[str, Any] = {}
    original_run = ResearchAgent.run

    def spy_run(self: ResearchAgent, question: str, sources_per_sub_question: Optional[int] = None):
        observed["searcher_type"] = type(self.searcher)
        return original_run(self, question, sources_per_sub_question=sources_per_sub_question)

    def stub_ddg_search(self: DuckDuckGoSearcher, query: str, max_results: int = 10, retries: int = 3):
        observed["ddg_search_called_on"] = type(self)
        return [{"href": "https://www.postgresql.org/about/history/", "title": "PostgreSQL History"}]

    def stub_scrape_url(self: Any, url: str):
        observed["scrape_called_url"] = url
        return (
            "PostgreSQL History",
            "PostgreSQL was first released under that name in 1996 as an open source object-relational database.",
            "2024-01-15",
        )

    monkeypatch.setattr(ResearchAgent, "run", spy_run)
    monkeypatch.setattr(DuckDuckGoSearcher, "search_query", stub_ddg_search)
    monkeypatch.setattr("src.research_agent.scraper.ContentScraper.scrape_url", stub_scrape_url)
    monkeypatch.setattr(
        "src.research_agent.llm.local_ollama.OllamaClient.validate_ready",
        lambda self, require_exact_model=False: (False, "offline test sandbox"),
    )

    result = shared_mock_pipeline.run_from_query(
        "What year was PostgreSQL released?",
        sources_per_sub_question=1,
        max_retries=0,
        use_mock=False,
    )

    assert observed["searcher_type"] is DuckDuckGoSearcher
    assert observed["ddg_search_called_on"] is DuckDuckGoSearcher
    assert observed["scrape_called_url"] == "https://www.postgresql.org/about/history/"
    assert not issubclass(observed["searcher_type"], OfflineFixtureSearcher)
    assert result.summary["is_mock_search"] is False
    assert result.summary["search_mode"] == "live (DuckDuckGoSearcher)"
    assert result.status == "completed"


def test_empty_fixture_searcher_still_fails_validation(
    shared_mock_pipeline: FactForgePipeline,
) -> None:
    empty_agent = ResearchAgent(
        llm_client=MockLLMClient(),
        searcher=OfflineFixtureSearcher(fixtures=[]),
    )

    result_empty_catalog = shared_mock_pipeline.run_from_query(
        "Is PostgreSQL or MongoDB better?",
        research_agent=empty_agent,
        use_mock=True,
    )
    assert result_empty_catalog.status == "validation_failed"
    assert result_empty_catalog.validation["is_valid"] is False
    assert result_empty_catalog.summary["empty_retrieval"] is True
    assert result_empty_catalog.summary["pipeline_completed"] is False
    assert result_empty_catalog.summary["all_claims_terminal"] is False
    assert result_empty_catalog.summary["all_claims_resolved"] is False
    assert result_empty_catalog.summary["has_unresolved_contradictions"] is False
    assert result_empty_catalog.summary["has_exhausted_retries"] is False
    assert result_empty_catalog.summary["resolution_status"] == "incomplete"
    assert result_empty_catalog.summary["verification_succeeded"] is False
    assert result_empty_catalog.summary["is_mock_search"] is True

    result_unmatched = shared_mock_pipeline.run_from_query(
        "obscure nonexistent topic xyzzy987",
        use_mock=True,
    )
    assert result_unmatched.status == "validation_failed"
    assert result_unmatched.validation["is_valid"] is False
    assert result_unmatched.summary["empty_retrieval"] is True
    assert result_unmatched.summary["pipeline_completed"] is False
    assert result_unmatched.summary["all_claims_terminal"] is False
    assert result_unmatched.summary["all_claims_resolved"] is False
    assert result_unmatched.summary["has_unresolved_contradictions"] is False
    assert result_unmatched.summary["has_exhausted_retries"] is False
    assert result_unmatched.summary["resolution_status"] == "incomplete"
    assert result_unmatched.summary["verification_succeeded"] is False

