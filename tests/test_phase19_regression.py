"""Offline regression tests for Phase 19: Track 3 Orchestration & Synthesis Hardening."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

from src.data.data_validator import ResearchDataValidator
from src.data.research_loader import ResearchDataLoader
from src.orchestration import (
    ClaimLifecycleState,
    ClaimStateMachine,
    ConfidenceScorer,
    FactForgeOrchestrator,
    OrchestratedClaimResult,
    ReportSynthesizer,
    ResearchAgentProvider,
    RetryRouter,
    StaticFixtureResearchProvider,
    TransitionLogger,
)
from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.base import BaseLLMClient
from src.research_agent.search_engine import DuckDuckGoSearcher


REF_DATE = date(2026, 12, 5)


class _StubLLM(BaseLLMClient):
    def __init__(self, payload: Dict[str, Any]):
        self.payload = payload

    def is_available(self) -> bool:
        return True

    def generate_json(self, prompt: str, system_prompt: str = "", **kwargs: Any) -> Dict[str, Any]:
        return dict(self.payload)


class _DeterministicVerifier:
    """Offline verifier supporting evaluate_entailment and filter_independent_sources."""

    def __init__(
        self,
        verdicts_by_pair: Dict[tuple[str, str], str],
        redundant_pairs: set[tuple[str, str]] | None = None,
    ) -> None:
        self.verdicts_by_pair = verdicts_by_pair
        self.redundant_pairs = redundant_pairs or set()
        self.cache_hits = 0

    def filter_independent_sources(
        self, sources: List[Dict[str, Any]], threshold: float = 0.90
    ) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        kept_ids: set[str] = set()
        for src in sources:
            sid = str(src.get("source_id", ""))
            is_dup = any((kid, sid) in self.redundant_pairs or (sid, kid) in self.redundant_pairs for kid in kept_ids)
            if not is_dup:
                kept.append(src)
                kept_ids.add(sid)
        return kept

    def evaluate_entailment(self, claim: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, str]:
        cid = str(claim["claim_id"])
        sid = str(source["source_id"])
        rel = self.verdicts_by_pair.get((cid, sid), "unrelated")
        if rel == "support":
            return {
                "relation": "support",
                "verdict": "SUPPORTED",
                "evidence_quote": source.get("raw_text", "")[:120],
                "reasoning": f"{sid} supports {cid}.",
            }
        if rel == "contradict":
            return {
                "relation": "contradict",
                "verdict": "CONTRADICTED",
                "evidence_quote": source.get("raw_text", "")[:120],
                "reasoning": f"{sid} contradicts {cid}.",
            }
        return {
            "relation": "unrelated",
            "verdict": "INSUFFICIENT_EVIDENCE",
            "evidence_quote": "",
            "reasoning": f"{sid} has insufficient evidence for {cid}.",
        }

    def assign_verification_status(self, result: Dict[str, Any]) -> str:
        sup = len(result.get("supporting_sources", []))
        con = len(result.get("contradicting_sources", []))
        if con > 0:
            return "contradicted"
        if sup >= 2:
            return "supported"
        if sup == 1:
            return "partially_supported"
        return "unsupported"


def _make_orchestrator(
    verifier: Any,
    provider: Any,
    *,
    qwen_synth: Any = None,
    use_mock_synth: bool = True,
    max_retries: int = 1,
) -> FactForgeOrchestrator:
    sm = ClaimStateMachine(max_retries=max_retries)
    logger = TransitionLogger()
    loader = ResearchDataLoader()
    validator = ResearchDataValidator()
    router = RetryRouter(
        research_provider=provider,
        claim_verifier=verifier,  # type: ignore[arg-type]
        data_validator=validator,
        state_machine=sm,
        transition_logger=logger,
        max_retries=max_retries,
    )
    return FactForgeOrchestrator(
        data_loader=loader,
        data_validator=validator,
        claim_verifier=verifier,  # type: ignore[arg-type]
        state_machine=sm,
        transition_logger=logger,
        retry_router=router,
        confidence_scorer=ConfidenceScorer(),
        report_synthesizer=ReportSynthesizer(qwen_model=qwen_synth, use_mock=use_mock_synth),
        research_provider=provider,
    )


# ---------------------------------------------------------------------------
# 1 & 4. Duplicate URL Exclusion in Re-Research & Orchestration Canonicalization
# ---------------------------------------------------------------------------


def test_re_research_skips_existing_urls_and_reaches_new_candidates() -> None:
    """ResearchAgentProvider forwards existing_urls so search_and_scrape advances past already-seen URLs."""
    scraped_urls: List[str] = []

    class _StubScraper:
        def extract_domain(self, url: str) -> str:
            return "example.org"

        def is_url_unavailable(self, url: str) -> bool:
            return False

        def scrape_url(self, url: str):
            scraped_urls.append(url)
            return (
                "App 3.14 Deep Dive",
                "App 3.14 adds feature X, feature Y, and asynchronous debugging capabilities in 2025.",
                "2025-10-13",
            )

    searcher = DuckDuckGoSearcher(scraper=_StubScraper(), max_per_domain=5)
    searcher.search_query = lambda query, max_results=10: [  # type: ignore[method-assign]
        {"href": "https://docs.example.org/3.14/whatsnew.html", "title": "Already Initial 1"},
        {"href": "https://blog.example.org/3.14-post", "title": "Already Initial 2"},
        {"href": "https://deepdive.example.org/python-314-guide", "title": "Net New Deep Dive"},
    ]

    llm = _StubLLM(
        {
            "claims": [
                {
                    "claim": "App 3.14 adds asynchronous debugging capabilities.",
                    "quote": "App 3.14 adds feature X, feature Y, and asynchronous debugging capabilities in 2025.",
                }
            ]
        }
    )
    agent = ResearchAgent(llm_client=llm, searcher=searcher)
    provider = ResearchAgentProvider(research_agent=agent)

    from src.orchestration.schemas import ResearchProviderInput, RetryReason

    out = provider.fetch_tie_breaker(
        ResearchProviderInput(
            original_query="What features were added in App 3.14?",
            claim_id="CLM-001",
            claim_text="App 3.14 adds asynchronous debugging capabilities.",
            sub_question_id="SUB-001",
            question_text="What features were added in App 3.14?",
            reason=RetryReason.HALLUCINATION,
            attempt_number=1,
            existing_source_ids=["SRC-001", "SRC-002"],
            existing_urls=[
                "https://docs.example.org/3.14/whatsnew.html/",
                "https://blog.example.org/3.14-post#top",
            ],
        )
    )

    assert scraped_urls == ["https://deepdive.example.org/python-314-guide"]
    assert len(out.sources) == 1
    assert out.sources[0]["url"] == "https://deepdive.example.org/python-314-guide"


def test_orchestrator_canonicalizes_duplicate_retry_urls_and_keeps_independence_consistent() -> None:
    """
    When multiple claim retries fetch the same canonical URL under different retry IDs
    (SRC-902, SRC-905, SRC-908), orchestrator canonicalizes to one unique source entry
    and keeps sources_metadata.is_independent consistent with source_citations.is_independent.
    """
    base_data = {
        "original_query": "What features are in App 3.14?",
        "sub_questions": [
            {"sub_question_id": "SUB-001", "question_text": "What features are in App 3.14?"}
        ],
        "sources": [
            {
                "source_id": "SRC-001",
                "url": "https://docs.example.org/3.14/whatsnew.html",
                "domain": "docs.example.org",
                "title": "What's new in App 3.14",
                "raw_text": (
                    "App 3.14 is a stable release. App 3.14 adds subinterpreters in the standard library. "
                    "Emscripten is officially supported."
                ),
                "published_date": "2025-10-07",
            },
            {
                "source_id": "SRC-002",
                "url": "https://docs.example.org/3.14/whatsnew-dup.html",
                "domain": "docs.example.org",
                "title": "Duplicate Summary",
                "raw_text": (
                    "App 3.14 is a stable release. App 3.14 adds subinterpreters in the standard library. "
                    "Emscripten is officially supported."
                ),
                "published_date": "2025-10-07",
            },
        ],
        "extracted_claims": [
            {
                "claim_id": "CLM-001",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-001",
                "claim_text": "App 3.14 is a stable release of App.",
                "exact_quote": "App 3.14 is a stable release.",
                "confidence_at_retrieval": 0.95,
            },
            {
                "claim_id": "CLM-002",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-001",
                "claim_text": "App 3.14 adds subinterpreters to the standard library.",
                "exact_quote": "subinterpreters in the standard library.",
                "confidence_at_retrieval": 0.95,
            },
            {
                "claim_id": "CLM-003",
                "sub_question_id": "SUB-001",
                "source_id": "SRC-001",
                "claim_text": "App 3.14 supports Emscripten Tier 3 builds.",
                "exact_quote": "Emscripten is officially supported.",
                "confidence_at_retrieval": 0.95,
            },
        ],
    }

    shared_retry_url = "https://vendorblog.example.com/article/app-314-deep-dive"
    provider = StaticFixtureResearchProvider(
        fixtures={
            ("CLM-001", 1): [
                {
                    "source_id": "SRC-902",
                    "url": shared_retry_url,
                    "domain": "vendorblog.example.com",
                    "title": "App 3.14 Deep Dive",
                    "raw_text": "App 3.14 stable release with Emscripten Tier 3 builds.",
                    "published_date": "2025-10-13",
                    "is_independent": True,
                }
            ],
            ("CLM-002", 1): [
                {
                    "source_id": "SRC-905",
                    "url": shared_retry_url + "/",
                    "domain": "vendorblog.example.com",
                    "title": "App 3.14 Deep Dive",
                    "raw_text": "App 3.14 stable release with Emscripten Tier 3 builds.",
                    "published_date": "2025-10-13",
                    "is_independent": True,
                }
            ],
            ("CLM-003", 1): [
                {
                    "source_id": "SRC-908",
                    "url": shared_retry_url + "#overview",
                    "domain": "vendorblog.example.com",
                    "title": "App 3.14 Deep Dive",
                    "raw_text": "App 3.14 stable release with Emscripten Tier 3 builds.",
                    "published_date": "2025-10-13",
                    "is_independent": True,
                }
            ],
        }
    )

    # Mark SRC-002 as initial duplicate of SRC-001; CLM-001 and CLM-003 supported by shared retry URL
    verifier = _DeterministicVerifier(
        verdicts_by_pair={
            ("CLM-001", "SRC-902"): "support",
            ("CLM-003", "SRC-908"): "support",
        },
        redundant_pairs={("SRC-001", "SRC-002")},
    )

    orch = _make_orchestrator(verifier, provider, use_mock_synth=True, max_retries=1)
    result = orch.run(base_data, synthesize=True, reference_date=REF_DATE)

    meta_by_id = {m["source_id"]: m for m in result.sources_metadata}
    assert "SRC-902" in meta_by_id
    assert "SRC-905" not in meta_by_id
    assert "SRC-908" not in meta_by_id
    assert meta_by_id["SRC-002"]["is_independent"] is False
    assert meta_by_id["SRC-902"]["is_independent"] is True
    assert "SRC-902" in result.independent_source_ids
    assert result.total_sources == len(result.sources_metadata)

    # Cited source_citations must match sources_metadata.is_independent identically
    assert result.synthesized_report is not None
    citations = {c.source_id: c for c in result.synthesized_report.source_citations}
    assert set(citations.keys()) == {"SRC-902"}
    assert citations["SRC-902"].is_independent is meta_by_id["SRC-902"]["is_independent"]
    assert citations["SRC-902"].cited_by_claims == ["CLM-001", "CLM-003"]

    # CLM-002 exhausted cleanly on SRC-902 without creating a duplicate source row
    c2 = next(c for c in result.claims if c.claim_id == "CLM-002")
    assert c2.effective_status == "unsupported"
    assert "SRC-902" in c2.unrelated_sources
    assert "SRC-905" not in c2.unrelated_sources


# ---------------------------------------------------------------------------
# 2. Confidence Exclusion of Non-Independent Supporting Duplicates
# ---------------------------------------------------------------------------


def test_confidence_scorer_excludes_non_independent_duplicate_supporting_sources() -> None:
    """Explicit is_independent=False duplicates must not inflate independent corroboration or diversity."""
    scorer = ConfidenceScorer()
    meta = {
        "SRC-1": {
            "source_id": "SRC-1",
            "domain": "python.org",
            "published_date": "2025-10-07",
            "is_independent": True,
        },
        "SRC-DUP": {
            "source_id": "SRC-DUP",
            "domain": "mirrorblog.example.net",
            "published_date": "2025-10-07",
            "is_independent": False,
        },
    }

    scored = scorer.score(
        claim={"claim_id": "CLM-1", "confidence_at_retrieval": 0.95},
        supporting_sources=["SRC-1", "SRC-DUP"],
        source_metadata=meta,
        effective_status="partially_supported",
        reference_date=REF_DATE,
    )

    assert scored.breakdown.source_agreement == 0.55
    assert scored.breakdown.independent_diversity == 0.50
    assert any("Non-independent duplicate" in note for note in scored.breakdown.notes)


# ---------------------------------------------------------------------------
# 3. Synthesis Partial-Support Reliability & Strict Validation
# ---------------------------------------------------------------------------


def test_synthesis_prompt_and_retry_explicitly_guide_partial_support_without_weakening_validation() -> None:
    """Prompt guides 'partially supported' explicitly; attempt 1 omission retries strictly; fallback holds."""
    sources = [
        {
            "source_id": "SRC-004",
            "url": "https://www.python.org/downloads/release/python-3140/",
            "domain": "python.org",
            "title": "Python Release Python 3.14.0",
            "raw_text": "Release date: Oct. 7, 2025",
            "published_date": "2025-10-07",
            "is_independent": True,
        }
    ]
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "When was App 3.14 officially released?"}
    ]
    scorer = ConfidenceScorer()
    claims = [
        OrchestratedClaimResult(
            claim_id="CLM-004",
            sub_question_id="SUB-001",
            claim_text="App 3.14 was officially released on October 7, 2025.",
            origin_source_id="SRC-004",
            final_state=ClaimLifecycleState.VERIFIED_PARTIAL,
            effective_status="partially_supported",
            verifier_raw_status="partially_supported",
            supporting_sources=["SRC-004"],
            confidence=scorer.score(
                {"claim_id": "CLM-004", "confidence_at_retrieval": 0.95},
                supporting_sources=["SRC-004"],
                source_metadata={"SRC-004": sources[0]},
                effective_status="partially_supported",
                reference_date=REF_DATE,
            ),
        )
    ]

    prompts_seen: List[str] = []

    class _RetrySuccessQwen:
        def __init__(self) -> None:
            self.calls = 0

        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            self.calls += 1
            prompts_seen.append(user_prompt)
            if self.calls == 1:
                return {
                    "executive_summary": "CLM-004 states App 3.14 was released on October 7, 2025 according to SRC-004.",
                    "sub_question_summaries": {
                        "SUB-001": "CLM-004 is partially supported by SRC-004."
                    },
                }
            return {
                "executive_summary": (
                    "1 claim is partially supported: CLM-004 confirms App 3.14 was officially released on "
                    "October 7, 2025 (SRC-004)."
                ),
                "sub_question_summaries": {
                    "SUB-001": "CLM-004 is partially supported by SRC-004."
                },
            }

    qwen = _RetrySuccessQwen()
    report = ReportSynthesizer(qwen_model=qwen, use_mock=False).synthesize(
        "When was App 3.14 officially released?",
        sub_qs,
        claims,
        sources=sources,
    )

    assert qwen.calls == 2
    assert "explicitly include the phrase 'partially supported'" in prompts_seen[0]
    assert "using the words 'partially supported'" in prompts_seen[1]
    assert report.synthesis_mode == "qwen"
    assert "partially supported" in report.executive_summary.lower()
    assert report.cited_source_ids == ["SRC-004"]
