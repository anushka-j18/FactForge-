"""Offline regression tests for Phase 21: Unsupported-Claim Synthesis Safety."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

from src.orchestration import (
    ClaimLifecycleState,
    ConfidenceScorer,
    ExhaustionReason,
    OrchestratedClaimResult,
    ReportSynthesizer,
)


REF_DATE = date(2026, 12, 5)


class _SequenceQwen:
    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: int = 0
        self.prompts: List[str] = []

    def generate_json(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024
    ) -> Dict[str, Any]:
        self.calls += 1
        self.prompts.append(user_prompt)
        return dict(self.responses[min(self.calls - 1, len(self.responses) - 1)])


def _make_claim(
    claim_id: str,
    sub_question_id: str,
    claim_text: str,
    status: str,
    supporting_sources: List[str] | None = None,
    unrelated_sources: List[str] | None = None,
    source_meta: Dict[str, Dict[str, Any]] | None = None,
) -> OrchestratedClaimResult:
    sup = supporting_sources or []
    unrel = unrelated_sources or []
    scorer = ConfidenceScorer()
    conf = scorer.score(
        {"claim_id": claim_id, "confidence_at_retrieval": 0.95},
        supporting_sources=sup,
        unrelated_sources=unrel,
        source_metadata=source_meta or {},
        dispatched_retries=1 if status == "unsupported" else 0,
        effective_status=status,
        reference_date=REF_DATE,
    )
    if status == "supported":
        state = ClaimLifecycleState.VERIFIED_SUPPORTED
        exhaustion = None
    elif status == "partially_supported":
        state = ClaimLifecycleState.VERIFIED_PARTIAL
        exhaustion = None
    else:
        state = ClaimLifecycleState.RETRY_EXHAUSTED
        exhaustion = ExhaustionReason.NO_USABLE_NEW_SOURCES

    return OrchestratedClaimResult(
        claim_id=claim_id,
        sub_question_id=sub_question_id,
        claim_text=claim_text,
        origin_source_id="SRC-001",
        final_state=state,
        effective_status=status,
        verifier_raw_status=status,
        exhaustion_reason=exhaustion,
        supporting_sources=sup,
        unrelated_sources=unrel,
        dispatched_retries=1 if status == "unsupported" else 0,
        confidence=conf,
    )


def _phase20_all_unsupported_setup():
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://docs.python.org/3/whatsnew/3.14.html",
            "domain": "docs.python.org",
            "title": "What's new in Python 3.14",
            "raw_text": "Release highlights for Python 3.14.",
            "published_date": "2025-10-07",
            "is_independent": True,
        }
    ]
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What are the major features introduced in Python 3.14?"},
        {"sub_question_id": "SUB-002", "question_text": "When was Python 3.14 officially released?"},
    ]
    claims = [
        _make_claim(
            "CLM-001",
            "SUB-001",
            "Python 3.14 is a stable release of the Python programming language.",
            "unsupported",
            unrelated_sources=["SRC-001"],
        ),
        _make_claim(
            "CLM-002",
            "SUB-001",
            "The biggest changes in Python 3.14 include template string literals, deferred evaluation of annotations, and support for subinterpreters.",
            "unsupported",
            unrelated_sources=["SRC-001"],
        ),
        _make_claim(
            "CLM-003",
            "SUB-001",
            "Python 3.14 introduces significant improvements to the C API, including platform support enhancements such as Emscripten being officially supported.",
            "unsupported",
            unrelated_sources=["SRC-001"],
        ),
    ]
    return sources, sub_qs, claims


def test_phase20_all_unsupported_facts_and_officially_announced_rejected_and_fallback_preserves_all() -> None:
    """Exact Phase 20 unsafe Qwen summary must be rejected twice and fall back deterministically."""
    sources, sub_qs, claims = _phase20_all_unsupported_setup()
    unsafe_payload = {
        "executive_summary": (
            "Python 3.14 is a stable release of the Python programming language, introduced major features "
            "like template strings and deferred evaluation of annotations. The official release date is not "
            "specified but has been officially announced."
        ),
        "sub_question_summaries": {
            "SUB-001": (
                "Python 3.14 is a stable release of the Python programming language, introducing major features "
                "like template strings and deferred evaluation of annotations."
            ),
            "SUB-002": "Sub-question remains unanswered due to zero claims.",
        },
    }
    qwen = _SequenceQwen([unsafe_payload, unsafe_payload])
    report = ReportSynthesizer(qwen_model=qwen, use_mock=False).synthesize(
        "What are the major features introduced in Python 3.14, and when was it officially released?",
        sub_qs,
        claims,
        sources=sources,
    )

    assert qwen.calls == 2
    assert "ALL-UNSUPPORTED TEMPLATE" in qwen.prompts[0]
    assert "all 3 claim(s) are unsupported" in qwen.prompts[1]
    assert report.synthesis_mode == "deterministic_fallback"
    assert report.key_findings == []
    assert report.cited_source_ids == []
    assert [e.claim_id for e in report.claim_evidence] == ["CLM-001", "CLM-002", "CLM-003"]
    assert all(e.effective_status == "unsupported" for e in report.claim_evidence)
    assert "unsupported=3" in report.executive_summary
    assert any("CitationGroundingError" in lim for lim in report.limitations)


def test_all_unsupported_plus_no_claims_accepts_qualified_summary_without_false_facts() -> None:
    """When Qwen explicitly labels claims unsupported and unanswered sub-questions unverified, synthesis passes."""
    sources, sub_qs, claims = _phase20_all_unsupported_setup()
    qwen = _SequenceQwen(
        [
            {
                "executive_summary": (
                    "All 3 evaluated claims for SUB-001 (CLM-001, CLM-002, CLM-003) remain unsupported after "
                    "verification (confidence LOW), and SUB-002 remained unanswered."
                ),
                "sub_question_summaries": {
                    "SUB-001": "All extracted claims for SUB-001 remain unsupported with no corroborating sources.",
                    "SUB-002": "SUB-002 remained unanswered due to zero retrieved claims.",
                },
            }
        ]
    )
    report = ReportSynthesizer(qwen_model=qwen, use_mock=False).synthesize(
        "What are the major features introduced in Python 3.14, and when was it officially released?",
        sub_qs,
        claims,
        sources=sources,
    )

    assert qwen.calls == 1
    assert report.synthesis_mode == "qwen"
    assert report.sub_question_reports[0].overall_status == "unsupported"
    assert report.sub_question_reports[1].overall_status == "no_claims"


def test_false_officially_announced_assertion_for_unanswered_release_date_rejected() -> None:
    """Asserting an unanswered release-date sub-question was officially announced must raise CitationGroundingError."""
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://example.org/notes",
            "domain": "example.org",
            "title": "App 3.14 Notes",
            "raw_text": "App 3.14 adds template strings.",
            "published_date": "2025-10-07",
            "is_independent": True,
        }
    ]
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What features are in App 3.14?"},
        {"sub_question_id": "SUB-002", "question_text": "When was App 3.14 officially released?"},
    ]
    claims = [
        _make_claim(
            "CLM-001",
            "SUB-001",
            "App 3.14 adds template strings.",
            "supported",
            supporting_sources=["SRC-001"],
            source_meta={"SRC-001": sources[0]},
        )
    ]
    qwen = _SequenceQwen(
        [
            {
                "executive_summary": (
                    "CLM-001 is supported by SRC-001. The official release date has been officially announced."
                ),
                "sub_question_summaries": {
                    "SUB-001": "CLM-001 is supported by SRC-001.",
                    "SUB-002": "The official release date has been officially announced.",
                },
            },
            {
                "executive_summary": (
                    "CLM-001 is supported by SRC-001. The official release date has been officially announced."
                ),
                "sub_question_summaries": {
                    "SUB-001": "CLM-001 is supported by SRC-001.",
                    "SUB-002": "SUB-002 remained unanswered.",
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
    assert any("unanswered" in lim.lower() for lim in report.limitations)


def test_mixed_supported_and_unsupported_rejects_unqualified_unsupported_fact_and_allows_verified_fact() -> None:
    """
    In mixed outcomes, narrating a supported claim's facts cleanly is allowed, while narrating
    an unsupported claim as an established fact without qualification is rejected.
    """
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://example.org/release",
            "domain": "example.org",
            "title": "App 3.14 Release",
            "raw_text": "App 3.14 adds template strings.",
            "published_date": "2025-10-07",
            "is_independent": True,
        },
        {
            "source_id": "SRC-002",
            "url": "https://vendor.example.net/release",
            "domain": "vendor.example.net",
            "title": "App 3.14 Overview",
            "raw_text": "App 3.14 adds template strings.",
            "published_date": "2025-10-08",
            "is_independent": True,
        },
    ]
    src_map = {s["source_id"]: s for s in sources}
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What features are in App 3.14?"},
    ]
    claims = [
        _make_claim(
            "CLM-001",
            "SUB-001",
            "App 3.14 introduces template strings across the runtime.",
            "supported",
            supporting_sources=["SRC-001", "SRC-002"],
            source_meta=src_map,
        ),
        _make_claim(
            "CLM-002",
            "SUB-001",
            "App 3.14 officially supports Emscripten Tier 3 compilation targets.",
            "unsupported",
            unrelated_sources=["SRC-001", "SRC-002"],
            source_meta=src_map,
        ),
    ]

    # Attempt 1 states CLM-002 as an established fact; attempt 2 qualifies CLM-002 cleanly
    qwen = _SequenceQwen(
        [
            {
                "executive_summary": (
                    "App 3.14 introduces template strings across the runtime. "
                    "App 3.14 officially supports Emscripten Tier 3 compilation targets, while other details are unsupported."
                ),
                "sub_question_summaries": {
                    "SUB-001": "CLM-001 is supported; CLM-002 is unsupported."
                },
            },
            {
                "executive_summary": (
                    "App 3.14 introduces template strings across the runtime (CLM-001 supported by SRC-001 and SRC-002), "
                    "whereas CLM-002 regarding Emscripten Tier 3 targets remains unsupported."
                ),
                "sub_question_summaries": {
                    "SUB-001": "CLM-001 is supported; CLM-002 remains unsupported."
                },
            },
        ]
    )

    report = ReportSynthesizer(qwen_model=qwen, use_mock=False).synthesize(
        "What features are in App 3.14?",
        sub_qs,
        claims,
        sources=sources,
    )

    assert qwen.calls == 2
    assert "MIXED-OUTCOME TEMPLATE" in qwen.prompts[0]
    assert report.synthesis_mode == "qwen"
    assert report.cited_source_ids == ["SRC-001", "SRC-002"]


def test_mixed_partially_supported_and_unsupported_preserves_distinction_and_citations() -> None:
    """Mixed partially_supported + unsupported must require both partial-support and unsupported distinction."""
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://example.org/release",
            "domain": "example.org",
            "title": "App 3.14 Release",
            "raw_text": "Release date: Oct. 7, 2025",
            "published_date": "2025-10-07",
            "is_independent": True,
        }
    ]
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What features are in App 3.14?"},
        {"sub_question_id": "SUB-002", "question_text": "When was App 3.14 released?"},
    ]
    claims = [
        _make_claim(
            "CLM-001",
            "SUB-001",
            "App 3.14 includes deferred annotations.",
            "unsupported",
            unrelated_sources=["SRC-001"],
        ),
        _make_claim(
            "CLM-002",
            "SUB-002",
            "App 3.14 was officially released on October 7, 2025.",
            "partially_supported",
            supporting_sources=["SRC-001"],
            source_meta={"SRC-001": sources[0]},
        ),
    ]

    # Attempt 1 asserts CLM-001 as fact while naming partially_supported CLM-002 -> rejected
    # Attempt 2 properly marks CLM-001 unsupported and CLM-002 partially supported -> accepted
    qwen = _SequenceQwen(
        [
            {
                "executive_summary": (
                    "CLM-002 is partially supported by SRC-001. App 3.14 includes deferred annotations."
                ),
                "sub_question_summaries": {
                    "SUB-001": "App 3.14 includes deferred annotations.",
                    "SUB-002": "CLM-002 is partially supported by SRC-001.",
                },
            },
            {
                "executive_summary": (
                    "CLM-002 is partially supported by SRC-001 (October 7, 2025), while CLM-001 "
                    "(deferred annotations) remains unsupported."
                ),
                "sub_question_summaries": {
                    "SUB-001": "CLM-001 remains unsupported with no corroborating evidence.",
                    "SUB-002": "CLM-002 is partially supported by SRC-001.",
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
    assert report.synthesis_mode == "qwen"
    assert report.cited_source_ids == ["SRC-001"]
    assert len(report.key_findings) == 1
    assert "CLM-002" in report.key_findings[0]
