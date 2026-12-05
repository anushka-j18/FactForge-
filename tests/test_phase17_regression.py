"""Offline regression tests for Phase 17: Search Resilience, Exact Version Grounding, and Synthesis Reliability."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

import pytest

from src.data.text_normalization import (
    are_claim_dates_and_numbers_grounded_in_quote,
    extract_version_identifiers,
    is_quote_relevant_to_claim,
)
from src.orchestration import (
    ClaimLifecycleState,
    ConfidenceScorer,
    ExhaustionReason,
    OrchestratedClaimResult,
    ReportSynthesizer,
)
from src.pipeline import FactForgePipeline
from src.research_agent.agent import ResearchAgent
from src.research_agent.claim_extractor import ClaimExtractor
from src.research_agent.llm.base import BaseLLMClient
from src.research_agent.schemas import Source
from src.research_agent.search_engine import DuckDuckGoSearcher
from src.verification.claim_verifier import ClaimVerifier


class _StubLLM(BaseLLMClient):
    def __init__(self, responses: Any):
        self._responses = list(responses) if isinstance(responses, list) else [responses]
        self._idx = 0

    def is_available(self) -> bool:
        return True

    def generate_json(self, prompt: str, system_prompt: str = "", **kwargs: Any) -> Dict[str, Any]:
        item = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return dict(item)


class _SequenceQwen:
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    def __init__(self, responses: List[Any]):
        self._responses = list(responses)
        self.calls: int = 0
        self.prompts: List[str] = []

    def generate_json(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024
    ) -> Dict[str, Any]:
        self.calls += 1
        self.prompts.append(user_prompt)
        item = self._responses[min(self.calls - 1, len(self._responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return dict(item)


class _NullIndependenceFilter:
    def _encode_texts(self, texts: List[str]):
        raise RuntimeError("Offline test: no sentence transformer")


def _make_verifier(qwen: _SequenceQwen) -> ClaimVerifier:
    verifier = ClaimVerifier(qwen_model=qwen)
    verifier.independence_filter = _NullIndependenceFilter()
    return verifier


# ---------------------------------------------------------------------------
# 1. Search Resilience & Error Telemetry
# ---------------------------------------------------------------------------


def test_search_falls_back_across_ddgs_backends_when_primary_connect_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When 'auto' (e.g. Startpage) hits ConnectError even with search_retries=1, fallback backend succeeds."""
    calls: List[str] = []

    class _FallbackDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def text(self, query: str, max_results: int = 10, backend: str = "auto") -> List[dict]:
            calls.append(backend)
            if backend == "auto":
                raise ConnectionError("ConnectError: Startpage connection refused (os error 61)")
            if backend == "duckduckgo":
                return [{"href": "https://docs.example.org/3.14/whatsnew", "title": "What's New"}]
            return []

    monkeypatch.setattr("src.research_agent.search_engine.DDGS", _FallbackDDGS)
    searcher = DuckDuckGoSearcher(search_retries=1)

    results = searcher.search_query("WidgetOS 3.14 features overview", max_results=5)

    assert len(results) == 1
    assert calls[:2] == ["auto", "duckduckgo"]
    assert searcher.last_search_status == "ok"
    assert searcher.last_search_error is None
    assert searcher.search_events[-1]["fallback_used"] is True
    assert searcher.search_events[-1]["prior_errors"][0]["category"] == "connection_error"


def test_search_distinguishes_connection_error_rate_limit_and_empty_without_poisoning_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider failures must not be misclassified or cached as genuine empty results."""
    mode = {"step": "connect_fail"}

    class _RoutedDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def text(self, query: str, max_results: int = 10, backend: str = "auto") -> List[dict]:
            if mode["step"] == "connect_fail":
                raise ConnectionError("tcp connect error: Connection refused")
            if mode["step"] == "rate_limit":
                raise RuntimeError("HTTP 429 Too Many Requests: ratelimit exceeded")
            if mode["step"] == "recovered":
                return [{"href": "https://example.org/recovered", "title": "Recovered"}]
            return []

    monkeypatch.setattr("src.research_agent.search_engine.DDGS", _RoutedDDGS)
    searcher = DuckDuckGoSearcher(search_retries=1)

    assert searcher.search_query("alpha query") == []
    assert searcher.last_search_status == "connection_error"
    assert searcher.last_search_error is not None
    # Connection failure must NOT poison cache: subsequent recovery call returns real results
    mode["step"] = "recovered"
    recovered = searcher.search_query("alpha query")
    assert len(recovered) == 1
    assert searcher.last_search_status == "ok"

    mode["step"] = "rate_limit"
    assert searcher.search_query("beta query") == []
    assert searcher.last_search_status == "rate_limited"

    mode["step"] = "genuine_empty"
    assert searcher.search_query("gamma obscure query") == []
    assert searcher.last_search_status == "empty_results"
    assert searcher.last_search_error is None


def test_research_agent_and_pipeline_preserve_search_error_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipeline summary and synthesized limitations must record provider search failures separately from empty hits."""
    monkeypatch.setattr("src.research_agent.search_engine.time.sleep", lambda _s: None)

    class _MixedSearchDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def text(self, query: str, max_results: int = 10, backend: str = "auto") -> List[dict]:
            if "features" in query.lower():
                raise ConnectionError("ConnectError: Startpage connection refused")
            return [{"href": "https://vendor.example.org/release-3140", "title": "App 3.14.0"}]

    monkeypatch.setattr("src.research_agent.search_engine.DDGS", _MixedSearchDDGS)

    class _StubScraper:
        def extract_domain(self, url: str) -> str:
            return "vendor.example.org"

        def is_url_unavailable(self, url: str) -> bool:
            return False

        def scrape_url(self, url: str):
            return (
                "App Release 3.14.0",
                "App Release 3.14.0\nRelease date: Oct. 7, 2025\nThis is the official 3.14.0 release.",
                "2025-10-07",
            )

    llm = _StubLLM(
        [
            {
                "sub_questions": [
                    "What are the major features introduced in App 3.14?",
                    "When was App 3.14 officially released?",
                ]
            },
            {
                "claims": [
                    {
                        "claim": "App 3.14 was officially released on October 7, 2025.",
                        "quote": "Release date: Oct. 7, 2025",
                    }
                ]
            },
        ]
    )
    searcher = DuckDuckGoSearcher(scraper=_StubScraper(), search_retries=1)
    agent = ResearchAgent(llm_client=llm, searcher=searcher, default_sources_per_sq=2)

    research_out = agent.run("What are the major features introduced in App 3.14, and when was it officially released?")
    assert research_out.metadata["search_error_count"] == 1
    assert research_out.metadata["search_errors"][0]["sub_question_id"] == "SUB-001"
    assert research_out.metadata["search_errors"][0]["status"] == "connection_error"

    pipeline = FactForgePipeline.from_config(use_mock=True)
    # Run from pre-created research output via pipeline helper simulation cleanly
    orchestrated = pipeline.run_orchestrated(research_out, max_retries=0, synthesize=True)
    # Verify pipeline._attach style metadata via run_from_query mock injection
    monkeypatch.setattr(pipeline, "run_from_query", pipeline.run_from_query)
    assert orchestrated.synthesized_report is not None

    # Exercise FactForgePipeline.run_from_query directly with injected ResearchAgent
    monkeypatch.setattr("src.pipeline.ResearchAgent", lambda **kwargs: agent)
    llm._idx = 0
    full_res = pipeline.run_from_query(
        "What are the major features introduced in App 3.14, and when was it officially released?",
        require_live_research_llm=False,
        max_retries=0,
        search_retries=1,
    )
    assert full_res.summary["search_error_count"] == 1
    assert full_res.summary["search_errors"][0]["status"] == "connection_error"
    assert any(
        "Search retrieval failed for SUB-001 (connection_error)" in lim
        for lim in full_res.synthesized_report.limitations
    )


# ---------------------------------------------------------------------------
# 2. Exact Version Grounding (Generic Software/Product Versions)
# ---------------------------------------------------------------------------


def test_extract_version_identifiers_excludes_currency_percent_and_units() -> None:
    text = "WidgetOS v20.11.1 improves 1.5x speed by 12.5% for $4.99 vs WidgetOS 20.11 and 2025.10.07 builds."
    assert extract_version_identifiers(text) == ("20.11.1", "20.11")


def test_patch_release_date_cannot_support_major_minor_release_claim() -> None:
    """A 3.14.4 release page must NOT ground a '3.14' release-date claim, while 3.14.0 GA and scoped 3.14.4 work."""
    # Patch 3.14.4 vs claim 3.14 -> rejected cleanly
    assert not are_claim_dates_and_numbers_grounded_in_quote(
        "RuntimeEngine 3.14 was officially released on April 7, 2026.",
        "Release date: April 7, 2026",
        source_title="RuntimeEngine Release RuntimeEngine 3.14.4",
    )
    assert not is_quote_relevant_to_claim(
        "RuntimeEngine 3.14 was officially released on April 7, 2026.",
        "Release date: April 7, 2026",
        source_title="RuntimeEngine Release RuntimeEngine 3.14.4",
    )

    # Properly scoped 3.14.4 claim on 3.14.4 source -> accepted
    assert are_claim_dates_and_numbers_grounded_in_quote(
        "RuntimeEngine 3.14.4 was officially released on April 7, 2026.",
        "Release date: April 7, 2026",
        source_title="RuntimeEngine Release RuntimeEngine 3.14.4",
    )

    # Initial 3.14.0 GA release cleanly grounds 3.14 release-date claim
    assert are_claim_dates_and_numbers_grounded_in_quote(
        "RuntimeEngine 3.14 was officially released on October 7, 2025.",
        "Release date: Oct. 7, 2025",
        source_title="RuntimeEngine Release RuntimeEngine 3.14.0",
    )

    # Major integer release (e.g. Postgres 16) vs minor/patch source (16.4) -> rejected
    assert not are_claim_dates_and_numbers_grounded_in_quote(
        "DatabaseEngine 16 was released on August 8, 2024.",
        "Release date: August 8, 2024",
        source_title="DatabaseEngine 16.4 Release Notes",
    )


def test_extractor_and_verifier_reject_patch_truncation_and_version_drift() -> None:
    """Both ClaimExtractor and ClaimVerifier reject claims that strip or conflate patch versions."""
    src_patch = Source(
        source_id="SRC-PATCH",
        url="https://vendor.example.org/releases/3.14.4",
        domain="vendor.example.org",
        title="Framework Release Framework 3.14.4",
        raw_text=(
            "Framework 3.14.4\nRelease date: April 7, 2026.\n"
            "Framework 3.14.4 fixes a socket cleanup regression in HTTP keepalive connections."
        ),
    )
    extractor = ClaimExtractor(
        llm_client=_StubLLM(
            {
                "claims": [
                    {
                        "claim": "Framework 3.14 was officially released on April 7, 2026.",
                        "quote": "Release date: April 7, 2026.",
                    },
                    {
                        "claim": "Framework 3.14.4 was officially released on April 7, 2026.",
                        "quote": "Release date: April 7, 2026.",
                    },
                ]
            }
        )
    )
    extracted = extractor.extract(
        src_patch,
        "When was Framework 3.14.4 officially released?",
        sub_question_id="SUB-001",
    )
    assert len(extracted) == 1
    assert "3.14.4" in extracted[0].claim_text

    # Feature truncation / version shift check in ClaimVerifier
    qwen = _SequenceQwen(
        [
            {
                "verdict": "SUPPORTED",
                "reasoning": "Matches release note.",
                "evidence_quote": "Framework 3.14.4 fixes a socket cleanup regression in HTTP keepalive connections.",
            },
            {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "reasoning": "Source is scoped to 3.14.4, not 3.14.",
                "evidence_quote": "",
            },
        ]
    )
    verifier = _make_verifier(qwen)
    res = verifier.verify(
        "Framework 3.14 fixes a socket cleanup regression in HTTP keepalive connections.",
        src_patch.raw_text,
        source_title=src_patch.title,
    )
    assert qwen.calls == 2
    assert res["verdict"] == "INSUFFICIENT_EVIDENCE"

    # Reverse truncation: claim asserts 2.4.3 while quote only says 2.4 -> rejected cleanly
    assert not is_quote_relevant_to_claim(
        "ServiceMesh 2.4.3 adds mTLS key rotation.",
        "ServiceMesh 2.4 adds mTLS key rotation.",
    )


# ---------------------------------------------------------------------------
# 3. Synthesis Reliability (Mixed no_claims + partially_supported)
# ---------------------------------------------------------------------------


def _make_mixed_partial_and_empty_inputs():
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://vendor.example.org/releases/3.14.0",
            "domain": "vendor.example.org",
            "title": "App 3.14.0",
            "raw_text": "Release date: Oct. 7, 2025",
            "published_date": "2025-10-07",
        }
    ]
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What features are in App 3.14?"},
        {"sub_question_id": "SUB-002", "question_text": "When was App 3.14 released?"},
    ]
    scorer = ConfidenceScorer()
    src_map = {s["source_id"]: s for s in sources}
    c1 = OrchestratedClaimResult(
        claim_id="CLM-001",
        sub_question_id="SUB-002",
        claim_text="App 3.14 was released on October 7, 2025.",
        origin_source_id="SRC-001",
        final_state=ClaimLifecycleState.VERIFIED_PARTIAL,
        effective_status="partially_supported",
        verifier_raw_status="partially_supported",
        supporting_sources=["SRC-001"],
        confidence=scorer.score(
            {"claim_id": "CLM-001", "confidence_at_retrieval": 0.95},
            supporting_sources=["SRC-001"],
            source_metadata=src_map,
            effective_status="partially_supported",
            reference_date=date(2026, 12, 5),
        ),
    )
    c2 = OrchestratedClaimResult(
        claim_id="CLM-002",
        sub_question_id="SUB-002",
        claim_text="App 3.14 was released on April 7, 2026.",
        origin_source_id="SRC-002",
        final_state=ClaimLifecycleState.RETRY_EXHAUSTED,
        effective_status="unsupported",
        verifier_raw_status="unsupported",
        exhaustion_reason=ExhaustionReason.UNRESOLVED_AFTER_NEW_EVIDENCE,
        supporting_sources=[],
        unrelated_sources=["SRC-001"],
        dispatched_retries=1,
        confidence=scorer.score(
            {"claim_id": "CLM-002", "confidence_at_retrieval": 0.95},
            supporting_sources=[],
            unrelated_sources=["SRC-001"],
            source_metadata=src_map,
            dispatched_retries=1,
            effective_status="unsupported",
            reference_date=date(2026, 12, 5),
        ),
    )
    return sources, sub_qs, [c1, c2]


def test_synthesis_prompt_and_retry_recover_mixed_no_claims_and_partial_support() -> None:
    """Prompt separates SUB-001 unanswered from SUB-002 findings, and 1-shot retry recovers from false no-claims."""
    sources, sub_qs, claims = _make_mixed_partial_and_empty_inputs()
    qwen = _SequenceQwen(
        [
            {
                "executive_summary": "No verified claims exist for this query.",
                "sub_question_summaries": {
                    "SUB-001": "SUB-001 remained unanswered with zero extracted claims.",
                    "SUB-002": "CLM-001 is partially supported by SRC-001; CLM-002 is unsupported.",
                },
            },
            {
                "executive_summary": (
                    "CLM-001 is partially supported by SRC-001 (App 3.14 released October 7, 2025), "
                    "CLM-002 is unsupported, and SUB-001 remained unanswered."
                ),
                "sub_question_summaries": {
                    "SUB-001": "SUB-001 remained unanswered because zero claims were retrieved.",
                    "SUB-002": "CLM-001 is partially supported by SRC-001; CLM-002 is unsupported.",
                },
            },
        ]
    )

    synth = ReportSynthesizer(qwen_model=qwen, use_mock=False)
    report = synth.synthesize(
        "What features are in App 3.14, and when was it released?",
        sub_qs,
        claims,
        sources=sources,
    )

    assert qwen.calls == 2
    assert "state that no verified claims exist" not in qwen.prompts[0].lower()
    assert "PARTIAL SUPPORT REQUIREMENT" in qwen.prompts[0]
    assert "PREVIOUS SYNTHESIS VALIDATION ERROR" in qwen.prompts[1]
    assert report.synthesis_mode == "qwen"
    assert report.sub_question_reports[0].overall_status == "no_claims"
    assert report.sub_question_reports[1].overall_status == "partially_supported"
    assert report.cited_source_ids == ["SRC-001"]


def test_synthesis_rejects_omitting_partial_support_and_keeps_deterministic_fallback() -> None:
    """Executive summary failing to acknowledge partially_supported claims must fall back cleanly without weakening validation."""
    sources, sub_qs, claims = _make_mixed_partial_and_empty_inputs()
    qwen = _SequenceQwen(
        [
            {
                "executive_summary": "CLM-002 is unsupported across available sources.",
                "sub_question_summaries": {
                    "SUB-001": "SUB-001 remained unanswered.",
                    "SUB-002": "CLM-001 is partially supported by SRC-001; CLM-002 is unsupported.",
                },
            },
            {
                "executive_summary": "No supported findings were established; CLM-002 remained unsupported.",
                "sub_question_summaries": {
                    "SUB-001": "SUB-001 remained unanswered.",
                    "SUB-002": "CLM-001 is partially supported by SRC-001; CLM-002 is unsupported.",
                },
            },
        ]
    )

    report = ReportSynthesizer(qwen_model=qwen, use_mock=False).synthesize(
        "What features are in App 3.14, and when was it released?",
        sub_qs,
        claims,
        sources=sources,
    )

    assert qwen.calls == 2
    assert report.synthesis_mode == "deterministic_fallback"
    assert "partially_supported=1" in report.executive_summary
    assert report.cited_source_ids == ["SRC-001"]
    assert any("CitationGroundingError" in lim for lim in report.limitations)
