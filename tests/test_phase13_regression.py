"""Offline regression tests for Phase 13 model reliability improvements (13A, 13B, 13C)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import httpx
import pytest
import torch

from src.data.text_normalization import are_claim_dates_and_numbers_grounded_in_quote
from src.models.qwen_model import QwenModel
from src.orchestration import (
    ClaimLifecycleState,
    ConfidenceScorer,
    OrchestratedClaimResult,
    ReportSynthesizer,
)
from src.pipeline import FactForgePipeline
from src.research_agent.claim_extractor import ClaimExtractor
from src.research_agent.llm.base import BaseLLMClient
from src.research_agent.llm.local_ollama import OllamaClient
from src.research_agent.schemas import Source
from src.research_agent.scraper import ContentScraper
from src.research_agent.search_engine import DuckDuckGoSearcher


def _http_response(status_code: int, text: str = "", json_data: Any = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


def test_qwen_model_uses_mps_fp16_and_falls_back_to_cpu_cleanly() -> None:
    class _FakeModule:
        def __init__(self, fail_mps: bool = False) -> None:
            self.fail_mps = fail_mps
            self.moved_to: List[Any] = []
            self.eval_called = False

        def to(self, *args: Any, **kwargs: Any):
            if args == ("mps",) and self.fail_mps:
                raise RuntimeError("Simulated MPS allocation failure")
            self.moved_to.append((args, kwargs))
            return self

        def eval(self) -> None:
            self.eval_called = True

    ok_mod = _FakeModule(fail_mps=False)
    with patch("src.models.qwen_model.torch.cuda.is_available", return_value=False), \
         patch("src.models.qwen_model.QwenModel._is_mps_available", return_value=True), \
         patch("src.models.qwen_model.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("src.models.qwen_model.AutoModelForCausalLM.from_pretrained", return_value=ok_mod) as mock_load:
        qwen_mps = QwenModel(model_name="Qwen/Qwen2.5-0.5B-Instruct", load_in_4bit=False)

    _, kwargs = mock_load.call_args
    assert kwargs["dtype"] == torch.float16
    assert "device_map" not in kwargs
    assert qwen_mps.device == "mps"
    assert ok_mod.eval_called is True

    fail_mod = _FakeModule(fail_mps=True)
    with patch("src.models.qwen_model.torch.cuda.is_available", return_value=False), \
         patch("src.models.qwen_model.QwenModel._is_mps_available", return_value=True), \
         patch("src.models.qwen_model.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("src.models.qwen_model.AutoModelForCausalLM.from_pretrained", return_value=fail_mod):
        qwen_fallback = QwenModel(model_name="Qwen/Qwen2.5-0.5B-Instruct", load_in_4bit=False)

    assert qwen_fallback.device == "cpu"
    assert fail_mod.eval_called is True


def test_resolve_default_model_respects_local_cache_without_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub_dir = tmp_path / "hf_hub"
    hub_dir.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_dir))

    with patch("src.pipeline.torch.cuda.is_available", return_value=False), \
         patch.object(FactForgePipeline, "_is_mps_available", return_value=True):
        # Not cached locally -> stays cleanly on cached 0.5B fallback (no unapproved download)
        assert FactForgePipeline.resolve_default_model() == "Qwen/Qwen2.5-0.5B-Instruct"

        # Once 1.5B exists in local HF cache -> auto-selects 1.5B on MPS
        snap = hub_dir / "models--Qwen--Qwen2.5-1.5B-Instruct" / "snapshots" / "abc123"
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}", encoding="utf-8")
        assert FactForgePipeline.resolve_default_model() == "Qwen/Qwen2.5-1.5B-Instruct"


def test_ollama_client_retries_transient_timeout_and_sets_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted_payloads: List[Dict[str, Any]] = []
    responses: List[Any] = [
        httpx.ReadTimeout("timed out"),
        _http_response(
            200,
            json_data={
                "response": 'Result:\n```json\n{\n  "claims": [{"claim": "Line 1\nLine 2", "quote": "Exact quote"}],\n}\n```'
            },
        ),
    ]

    class _MockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> Any:
            return _http_response(200, json_data={"models": [{"name": "factforge-model:latest"}]})

        def post(self, url: str, json: Dict[str, Any]) -> Any:
            posted_payloads.append(json)
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    monkeypatch.setattr("src.research_agent.llm.local_ollama.httpx.Client", _MockClient)
    monkeypatch.setattr("src.research_agent.llm.local_ollama.time.sleep", lambda _s: None)

    client = OllamaClient(model="factforge-model", max_retries=1, num_predict=512, num_ctx=4096)
    parsed = client.generate_json("Extract claims")

    assert len(posted_payloads) == 2
    assert posted_payloads[0]["options"]["num_predict"] == 512
    assert posted_payloads[0]["options"]["num_ctx"] == 4096
    assert parsed["claims"][0]["claim"] == "Line 1\nLine 2"


def test_claim_extractor_rejects_ungrounded_date_and_off_facet_date_while_keeping_features() -> None:
    assert are_claim_dates_and_numbers_grounded_in_quote(
        "Python 3.14 was released on October 7, 2025.",
        "The biggest changes include template string literals and deferred evaluation of annotations.",
    ) is False
    assert are_claim_dates_and_numbers_grounded_in_quote(
        "Python 3.14 was released on October 7, 2025.",
        "Python 3.14 was released on 7 October 2025.",
    ) is True

    raw_text = (
        "What's new in Python 3.14. "
        "Python 3.14 was released on 7 October 2025. "
        "The biggest changes include template string literals, deferred evaluation of annotations, "
        "and support for subinterpreters in the standard library."
    )
    src = Source(
        source_id="SRC-001",
        url="https://docs.python.org/3.14/whatsnew/3.14.html",
        domain="docs.python.org",
        title="What's new in Python 3.14",
        raw_text=raw_text,
    )

    class _MixedFeatureDateLLM(BaseLLMClient):
        def generate_json(self, prompt: str, system_prompt: str = "") -> Dict[str, Any]:
            return {
                "claims": [
                    # Defect 1: date in claim_text absent from quote
                    {
                        "claim": "Python 3.14 was released on October 7, 2025.",
                        "quote": "The biggest changes include template string literals, deferred evaluation of annotations, and support for subinterpreters in the standard library.",
                    },
                    # Defect 2: pure release-date claim emitted for a features sub-question
                    {
                        "claim": "Python 3.14 was released on October 7, 2025.",
                        "quote": "Python 3.14 was released on 7 October 2025.",
                    },
                    # Valid feature claim
                    {
                        "claim": "Python 3.14 introduces template string literals and subinterpreters in the standard library.",
                        "quote": "The biggest changes include template string literals, deferred evaluation of annotations, and support for subinterpreters in the standard library.",
                    },
                ]
            }

        def generate_text(self, prompt: str, system_prompt: str = "") -> str:
            return "{}"

        def is_available(self) -> bool:
            return True

    extractor = ClaimExtractor(llm_client=_MixedFeatureDateLLM())
    feature_claims = extractor.extract(
        src, "What new features were added in Python 3.14?", "SUB-001", max_claims=3
    )
    assert len(feature_claims) == 1
    assert "template string literals" in feature_claims[0].claim_text

    # When sub-question genuinely asks for release date, the matching-quote date claim is accepted
    date_claims = extractor.extract(
        src, "When did Python 3.14 become officially released?", "SUB-002", max_claims=3
    )
    assert any("October 7, 2025" in c.claim_text for c in date_claims)


def test_searcher_filters_toc_index_pages_and_cleans_auxiliaries() -> None:
    searcher = DuckDuckGoSearcher(max_per_domain=3)
    assert "did" not in searcher.clean_search_query("When did Python 3.14 become officially released?").lower()

    results = [
        {"href": "https://docs.python.org/3.14/contents.html", "title": "Python Documentation contents"},
        {"href": "https://docs.python.org/3.14/genindex.html", "title": "Index"},
        {"href": "https://docs.python.org/3.14/whatsnew/3.14.html", "title": "What's new in Python 3.14"},
        {"href": "https://www.python.org/downloads/release/python-3140/", "title": "Python Release Python 3.14.0"},
    ]
    filtered = searcher.filter_by_domain_diversity(results, target_n=4)
    urls = [item["href"] for item in filtered]
    assert "https://docs.python.org/3.14/contents.html" not in urls
    assert "https://docs.python.org/3.14/genindex.html" not in urls
    assert urls == [
        "https://docs.python.org/3.14/whatsnew/3.14.html",
        "https://www.python.org/downloads/release/python-3140/",
    ]


def test_searcher_skips_low_value_toc_content_on_scrape() -> None:
    toc_text = "\n".join(f"Section {i} Overview" for i in range(15))
    prose_text = (
        "Python 3.14 was released on October 7, 2025 with template string literals. "
        "It also provides deferred evaluation of annotations across typed modules."
    )

    class _StubScraper(ContentScraper):
        def scrape_url(self, url: str):
            if "contents" in url or "nav-list" in url:
                return ("Documentation Index", toc_text, None)
            return ("Python 3.14 Features", prose_text, "2025-10-07")

    searcher = DuckDuckGoSearcher(scraper=_StubScraper())
    searcher.search_query = lambda query, max_results=10: [  # type: ignore[method-assign]
        {"href": "https://docs.example.org/nav-list", "title": "Guide"},
        {"href": "https://docs.example.org/whatsnew", "title": "Python 3.14 Features"},
    ]
    sources = searcher.search_and_scrape("Python 3.14 new features", n=1)
    assert len(sources) == 1
    assert sources[0].url == "https://docs.example.org/whatsnew"


def test_synthesizer_accepts_concise_narrative_schema_and_assembles_deterministic_sections() -> None:
    sources = [
        {"source_id": "SRC-1", "url": "https://docs.python.org/3.14/", "domain": "docs.python.org", "title": "Python 3.14"},
        {"source_id": "SRC-2", "url": "https://python.org/release/314", "domain": "python.org", "title": "Release"},
    ]
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What features are in Python 3.14?"},
        {"sub_question_id": "SUB-002", "question_text": "When was Python 3.14 released?"},
    ]
    scorer = ConfidenceScorer()
    c1 = OrchestratedClaimResult(
        claim_id="CLM-001",
        sub_question_id="SUB-001",
        claim_text="Python 3.14 introduces template string literals.",
        origin_source_id="SRC-1",
        final_state=ClaimLifecycleState.VERIFIED_PARTIAL,
        effective_status="partially_supported",
        supporting_sources=["SRC-1"],
        confidence=scorer.score(
            {"claim_id": "CLM-001", "claim_text": "Python 3.14 introduces template string literals.", "confidence_at_retrieval": 0.95},
            supporting_sources=["SRC-1"],
            source_metadata={s["source_id"]: s for s in sources},
            effective_status="partially_supported",
            reference_date=date(2026, 12, 5),
        ),
    )
    c2 = OrchestratedClaimResult(
        claim_id="CLM-002",
        sub_question_id="SUB-002",
        claim_text="Python 3.14 was released on October 7, 2025.",
        origin_source_id="SRC-2",
        final_state=ClaimLifecycleState.VERIFIED_SUPPORTED,
        effective_status="supported",
        supporting_sources=["SRC-1", "SRC-2"],
        confidence=scorer.score(
            {"claim_id": "CLM-002", "claim_text": "Python 3.14 was released on October 7, 2025.", "confidence_at_retrieval": 0.95},
            supporting_sources=["SRC-1", "SRC-2"],
            source_metadata={s["source_id"]: s for s in sources},
            effective_status="supported",
            reference_date=date(2026, 12, 5),
        ),
    )

    class _NarrativeQwen:
        def __init__(self, payload: Dict[str, Any]) -> None:
            self.payload = payload
            self.user_prompts: List[str] = []

        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            self.user_prompts.append(user_prompt)
            return self.payload

    qwen_ok = _NarrativeQwen(
        {
            "executive_summary": "CLM-002 is supported across SRC-1 and SRC-2, while CLM-001 is partially supported by SRC-1.",
            "sub_question_summaries": {
                "SUB-001": "Python 3.14 introduces template string literals per SRC-1.",
                "SUB-002": "Python 3.14 was released on October 7, 2025 according to SRC-1 and SRC-2.",
            },
        }
    )
    report = ReportSynthesizer(qwen_model=qwen_ok, use_mock=False).synthesize(
        "What features are in Python 3.14 and when was it released?",
        sub_qs,
        [c1, c2],
        sources=sources,
    )
    assert "sub_question_summaries" in qwen_ok.user_prompts[0]
    assert report.synthesis_mode == "qwen"
    assert [r.sub_question_id for r in report.sub_question_reports] == ["SUB-001", "SUB-002"]
    assert report.sub_question_reports[0].cited_source_ids == ["SRC-1"]
    assert report.sub_question_reports[1].cited_source_ids == ["SRC-1", "SRC-2"]
    assert report.cited_source_ids == ["SRC-1", "SRC-2"]
    assert report.unresolved_conflicts == []

    # Missing SUB-002 in narrative map still triggers deterministic_fallback
    qwen_missing = _NarrativeQwen(
        {
            "executive_summary": "CLM-001 is partially supported by SRC-1.",
            "sub_question_summaries": {"SUB-001": "Feature summary."},
        }
    )
    fallback_rep = ReportSynthesizer(qwen_model=qwen_missing, use_mock=False).synthesize(
        "What features are in Python 3.14 and when was it released?",
        sub_qs,
        [c1, c2],
        sources=sources,
    )
    assert fallback_rep.synthesis_mode == "deterministic_fallback"
    assert [r.sub_question_id for r in fallback_rep.sub_question_reports] == ["SUB-001", "SUB-002"]
