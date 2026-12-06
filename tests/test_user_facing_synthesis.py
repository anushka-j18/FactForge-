"""Offline regression tests for user-facing Direct Answer, Verified Findings,
Unanswered Questions, Confidence & Limitations, and safety validation."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import unicodedata

import pymupdf
import pytest

from src.orchestration import (
    ClaimLifecycleState,
    ConfidenceScorer,
    ExhaustionReason,
    OrchestratedClaimResult,
    OrchestrationRunResult,
    ReportExporter,
    ReportSynthesizer,
)
from src.pipeline import FactForgePipeline
from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.schemas import Source


REF_DATE = date(2026, 12, 6)


class _SequenceQwen:
    def __init__(self, responses: List[Any]) -> None:
        self.responses = list(responses)
        self.calls: int = 0
        self.prompts: List[str] = []

    def generate_json(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024
    ) -> Any:
        self.calls += 1
        self.prompts.append(user_prompt)
        item = self.responses[min(self.calls - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return dict(item)


def _make_claim(
    claim_id: str,
    sub_question_id: str,
    claim_text: str,
    status: str,
    *,
    origin_source_id: str = "SRC-001",
    supporting_sources: List[str] | None = None,
    contradicting_sources: List[str] | None = None,
    unrelated_sources: List[str] | None = None,
    source_meta: Dict[str, Dict[str, Any]] | None = None,
    exhaustion_reason: ExhaustionReason | None = None,
) -> OrchestratedClaimResult:
    sup = supporting_sources or []
    con = contradicting_sources or []
    unrel = unrelated_sources or []
    scorer = ConfidenceScorer()
    conf = scorer.score(
        {"claim_id": claim_id, "confidence_at_retrieval": 0.95},
        supporting_sources=sup,
        contradicting_sources=con,
        unrelated_sources=unrel,
        source_metadata=source_meta or {},
        dispatched_retries=2 if status == "unsupported" else 0,
        effective_status=status,
        reference_date=REF_DATE,
    )
    if status == "supported":
        state = ClaimLifecycleState.VERIFIED_SUPPORTED
    elif status == "partially_supported":
        state = ClaimLifecycleState.VERIFIED_PARTIAL
    else:
        state = ClaimLifecycleState.RETRY_EXHAUSTED
        if exhaustion_reason is None:
            exhaustion_reason = ExhaustionReason.NO_USABLE_NEW_SOURCES

    return OrchestratedClaimResult(
        claim_id=claim_id,
        sub_question_id=sub_question_id,
        claim_text=claim_text,
        origin_source_id=origin_source_id,
        final_state=state,
        effective_status=status,
        verifier_raw_status=status,
        exhaustion_reason=exhaustion_reason,
        supporting_sources=sup,
        contradicting_sources=con,
        unrelated_sources=unrel,
        dispatched_retries=2 if status == "unsupported" else 0,
        confidence=conf,
    )


def _rest_vs_graphql_fixture():
    query = (
        "What are the major differences between REST APIs and GraphQL, "
        "and when should developers use each?"
    )
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://www.geeksforgeeks.org/graphql/graphql-vs-rest-which-is-better-for-apis/",
            "domain": "geeksforgeeks.org",
            "title": "REST vs GraphQL",
            "raw_text": "REST organizes endpoints around resources and HTTP verbs.",
            "published_date": "2024-01-08",
            "sub_question_id": "SUB-003",
            "is_independent": True,
        },
        {
            "source_id": "SRC-002",
            "url": "https://aws.amazon.com/compare/the-difference-between-graphql-and-rest/",
            "domain": "aws.amazon.com",
            "title": "GraphQL vs REST API - AWS",
            "raw_text": "REST uses HTTP methods such as GET, POST, PUT, PATCH, and DELETE.",
            "published_date": "2026-11-17",
            "sub_question_id": "SUB-003",
            "is_independent": True,
        },
    ]
    src_map = {s["source_id"]: s for s in sources}
    sub_qs = [
        {
            "sub_question_id": "SUB-001",
            "question_text": "What are the key features of RESTful APIs (comparing major and differences)?",
        },
        {
            "sub_question_id": "SUB-002",
            "question_text": "What are the main differences between REST and GraphQL in terms of data fetching?",
        },
        {
            "sub_question_id": "SUB-003",
            "question_text": "How do developers typically choose between using a REST API or a GraphQL API for their application?",
        },
    ]
    claims = [
        _make_claim(
            "CLM-001",
            "SUB-003",
            "REST APIs are organized around resources like /users and /products/1, using separate endpoints for different resources.",
            "partially_supported",
            supporting_sources=["SRC-001"],
            unrelated_sources=["SRC-002"],
            source_meta=src_map,
        ),
        _make_claim(
            "CLM-002",
            "SUB-003",
            "GraphQL clients request specific fields through the GraphQL schema defined by operations.",
            "unsupported",
            unrelated_sources=["SRC-001", "SRC-002"],
            source_meta=src_map,
            exhaustion_reason=ExhaustionReason.NO_USABLE_NEW_SOURCES,
        ),
        _make_claim(
            "CLM-003",
            "SUB-003",
            "REST APIs use HTTP methods like GET, POST, PUT, PATCH, and DELETE for data access or modification.",
            "supported",
            supporting_sources=["SRC-001", "SRC-002"],
            source_meta=src_map,
        ),
        _make_claim(
            "CLM-004",
            "SUB-003",
            "GraphQL APIs require a schema defining available types, fields, and operations to retrieve specific data.",
            "unsupported",
            unrelated_sources=["SRC-001", "SRC-002"],
            source_meta=src_map,
            exhaustion_reason=ExhaustionReason.UNRESOLVED_AFTER_NEW_EVIDENCE,
        ),
    ]
    return query, sources, sub_qs, claims


def test_mixed_rest_vs_graphql_produces_partial_answer_and_marks_unanswered_parts(tmp_path: Path) -> None:
    """
    REST vs GraphQL scenario with mixed supported, partially_supported, unsupported, and no_claims
    sub-questions produces grounded Direct Answer, Verified Findings, distinct Unanswered Questions,
    Confidence & Limitations, and identical consistency across JSON, Markdown, and PDF.
    """
    query, sources, sub_qs, claims = _rest_vs_graphql_fixture()
    qwen = _SequenceQwen([RuntimeError("Simulated Qwen synthesis outage")])
    report = ReportSynthesizer(qwen_model=qwen, use_mock=False).synthesize(
        query,
        sub_qs,
        claims,
        sources=sources,
    )

    assert report.synthesis_mode == "deterministic_fallback"
    assert report.overall_confidence > 0.0
    assert report.overall_confidence_label == "LOW"

    # 1. Direct Answer leads cleanly with verified REST facts + [SRC-*] citations, excludes GraphQL facts
    assert report.direct_answer.startswith("REST APIs use HTTP methods")
    assert "SRC-001, SRC-002" in report.direct_answer
    assert "(CLM-001)" not in report.direct_answer
    assert "(CLM-003)" not in report.direct_answer
    assert "partially supported" in report.direct_answer.lower()
    assert "GraphQL clients request specific fields" not in report.direct_answer
    assert "GraphQL APIs require a schema" not in report.direct_answer
    assert "What are the main differences between REST and GraphQL in terms of data fetching?" not in report.direct_answer
    assert "SUB-001" in report.direct_answer
    assert "SUB-002" in report.direct_answer
    assert "CLM-002" in report.direct_answer
    assert "CLM-004" in report.direct_answer

    # 2. Verified Findings contain ONLY supported and partially_supported claims with IDs, verdicts, citations
    assert [vf.claim_id for vf in report.verified_findings] == ["CLM-001", "CLM-003"]
    assert report.verified_findings[0].effective_status == "partially_supported"
    assert report.verified_findings[0].supporting_source_ids == ["SRC-001"]
    assert report.verified_findings[1].effective_status == "supported"
    assert report.verified_findings[1].supporting_source_ids == ["SRC-001", "SRC-002"]

    # 3. Unanswered Questions clearly separate no_claims vs unsupported claims
    by_sq = {u.sub_question_id: u for u in report.unanswered_questions}
    assert by_sq["SUB-001"].category == "no_evidence_retrieved"
    assert by_sq["SUB-002"].category == "no_evidence_retrieved"
    assert by_sq["SUB-003"].category == "insufficient_evidence"
    assert by_sq["SUB-003"].unsupported_claim_ids == ["CLM-002", "CLM-004"]

    # 4. Confidence & Limitations avoid probability claim
    disclaimer = report.confidence_assessment.get("heuristic_disclaimer", "").lower()
    assert "not probabilities of factual correctness" in disclaimer

    orch_result = OrchestrationRunResult(
        status="completed",
        mode="qwen (Qwen/Qwen2.5-0.5B-Instruct)",
        original_query=query,
        validation={"is_valid": True, "errors": [], "warnings": [], "summary": {}},
        total_sources=2,
        independent_sources_count=2,
        independent_source_ids=["SRC-001", "SRC-002"],
        claims=claims,
        synthesized_report=report,
        sub_questions=sub_qs,
        sources_metadata=sources,
        summary={
            "total_claims": 4,
            "supported": 1,
            "partially_supported": 1,
            "contradicted": 0,
            "unsupported": 2,
            "failed": 0,
            "overall_confidence": report.overall_confidence,
            "overall_confidence_label": report.overall_confidence_label,
            "pipeline_completed": True,
            "all_claims_terminal": True,
            "all_claims_resolved": False,
            "resolution_status": "completed_with_unresolved",
            "verification_succeeded": False,
            "unanswered_sub_questions": 2,
            "search_errors": [
                {"sub_question_id": "SUB-001", "status": "timeout", "error": "Timeout"},
                {"sub_question_id": "SUB-002", "status": "timeout", "error": "Timeout"},
            ],
        },
    )
    exported = ReportExporter.export(orch_result, report_dir=tmp_path, generate_pdf=True)
    md_text = Path(exported["markdown_path"]).read_text(encoding="utf-8")
    json_payload = json.loads(Path(exported["json_path"]).read_text(encoding="utf-8"))
    pdf_path = Path(exported["pdf_path"])
    assert pdf_path.exists()

    for heading in (
        "## 2. Direct Answer",
        "## 3. Verified Findings",
        "## 4. Unanswered Questions",
        "## 5. Confidence and Limitations",
        "### Questions With No Retrieved Evidence",
        "### Evaluated Claims / Parts With Insufficient Evidence",
    ):
        assert heading in md_text

    assert "Search retrieval failed (timeout)." in md_text
    assert "not probabilities of factual correctness" in md_text
    assert json_payload["synthesized_report"]["direct_answer"] == report.direct_answer
    assert len(json_payload["synthesized_report"]["verified_findings"]) == 2
    assert len(json_payload["synthesized_report"]["unanswered_questions"]) == 3

    doc = pymupdf.open(str(pdf_path))
    pdf_text = " ".join(
        unicodedata.normalize("NFKC", "\n".join(page.get_text("text") for page in doc)).split()
    )
    doc.close()
    assert "Direct Answer" in pdf_text
    assert "Verified Findings" in pdf_text
    assert "Unanswered Questions" in pdf_text
    assert "Confidence and Limitations" in pdf_text
    assert "GET, POST, PUT, PATCH, and DELETE" in pdf_text


def test_subquestions_with_no_claims_handled_distinctly_from_unsupported() -> None:
    """Sub-questions with zero retrieved claims must be reported under no_evidence_retrieved."""
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "When was GraphQL released?"},
        {"sub_question_id": "SUB-002", "question_text": "What are REST benchmarks?"},
    ]
    report = ReportSynthesizer(use_mock=True).synthesize(
        "When was GraphQL released and what are REST benchmarks?",
        sub_qs,
        claims=[],
        sources=[],
    )

    assert "could not be established" in report.direct_answer.lower()
    assert "no usable sources or verified claims" in report.direct_answer.lower()
    assert report.verified_findings == []
    assert [u.sub_question_id for u in report.unanswered_questions] == ["SUB-001", "SUB-002"]
    assert all(u.category == "no_evidence_retrieved" for u in report.unanswered_questions)
    assert "Questions With No Retrieved Evidence" in report.formatted_report
    assert "Evaluated Claims / Parts With Insufficient Evidence" not in report.formatted_report


def test_all_claims_unsupported_explicitly_states_no_reliable_answer() -> None:
    """When every evaluated claim is unsupported, Direct Answer must refuse to assert facts."""
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://example.org/api",
            "domain": "example.org",
            "title": "API Overview",
            "raw_text": "APIs transfer data over HTTP.",
            "published_date": "2025-10-01",
            "is_independent": True,
        }
    ]
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What is GraphQL adoption in 2026?"},
    ]
    claims = [
        _make_claim(
            "CLM-001",
            "SUB-001",
            "GraphQL eliminates 100% of backend latency in every system.",
            "unsupported",
            unrelated_sources=["SRC-001"],
            source_meta={"SRC-001": sources[0]},
        )
    ]

    report = ReportSynthesizer(use_mock=True).synthesize(
        "What is GraphQL adoption in 2026?",
        sub_qs,
        claims,
        sources=sources,
    )

    assert "could not be established" in report.direct_answer.lower()
    assert "eliminates 100% of backend latency" not in report.direct_answer
    assert report.verified_findings == []
    assert report.overall_confidence == 0.0
    assert report.overall_confidence_label == "LOW"
    assert len(report.unanswered_questions) == 1
    assert report.unanswered_questions[0].category == "insufficient_evidence"
    assert report.unanswered_questions[0].unsupported_claim_ids == ["CLM-001"]
    assert "Questions With No Retrieved Evidence" not in report.formatted_report
    assert "Evaluated Claims / Parts With Insufficient Evidence" in report.formatted_report


def test_qwen_synthesis_failure_falls_back_with_same_user_facing_structure() -> None:
    """
    If Qwen synthesis fails safety validation twice, deterministic fallback still emits
    all four user-facing sections (Direct Answer, Verified Findings, Unanswered Questions,
    Confidence and Limitations).
    """
    query, sources, sub_qs, claims = _rest_vs_graphql_fixture()
    bad_payload = {
        "direct_answer": (
            "REST uses HTTP methods without citations, and GraphQL APIs require a schema "
            "defining available types, fields, and operations."
        ),
        "executive_summary": "All claims resolved cleanly.",
        "sub_question_summaries": {
            "SUB-001": "SUB-001 has been officially confirmed.",
            "SUB-002": "SUB-002 was answered completely.",
            "SUB-003": "Everything in SUB-003 is supported.",
        },
    }
    qwen = _SequenceQwen([bad_payload, bad_payload])
    report = ReportSynthesizer(qwen_model=qwen, use_mock=False).synthesize(
        query, sub_qs, claims, sources=sources
    )

    assert qwen.calls == 2
    assert report.synthesis_mode == "deterministic_fallback"
    for section in (
        "## Direct Answer",
        "## Verified Findings",
        "## Unanswered Questions",
        "## Confidence and Limitations",
    ):
        assert section in report.formatted_report
    assert report.verified_findings[0].claim_id == "CLM-001"
    assert report.verified_findings[1].claim_id == "CLM-003"
    assert any("CitationGroundingError" in lim for lim in report.limitations)


def test_direct_answer_citation_grounding_and_unsupported_claim_blocking() -> None:
    """
    Verify Qwen direct_answer rejects:
    1) unverified unsupported factual narration,
    2) missing SRC-* citations when supporting sources exist,
    3) hallucinated SRC-* IDs,
    and accepts cleanly on corrective retry when corrected.
    """
    query, sources, sub_qs, claims = _rest_vs_graphql_fixture()

    # Case A: attempt 1 states unsupported CLM-002 as fact & omits SRC-001 citation; attempt 2 fixes both
    qwen_retry = _SequenceQwen(
        [
            {
                "direct_answer": (
                    "REST APIs use HTTP methods and GraphQL clients request specific fields "
                    "through the GraphQL schema defined by operations."
                ),
                "executive_summary": (
                    "CLM-003 is supported and CLM-001 is partially supported; CLM-002 and CLM-004 "
                    "are unsupported; SUB-001 and SUB-002 remained unanswered."
                ),
                "sub_question_summaries": {
                    "SUB-001": "SUB-001 remained unanswered with zero retrieved claims.",
                    "SUB-002": "SUB-002 remained unanswered with zero retrieved claims.",
                    "SUB-003": "CLM-003 supported; CLM-001 partially supported; CLM-002 and CLM-004 unsupported.",
                },
            },
            {
                "direct_answer": (
                    "Verified evidence indicates REST APIs use HTTP methods like GET, POST, PUT, PATCH, "
                    "and DELETE [SRC-001, SRC-002], and partially supported evidence notes separate resource "
                    "endpoints [SRC-001]. GraphQL claims (CLM-002, CLM-004) remain unsupported and SUB-001 "
                    "and SUB-002 returned no evidence."
                ),
                "executive_summary": (
                    "CLM-003 is supported [SRC-001, SRC-002] and CLM-001 is partially supported [SRC-001]; "
                    "CLM-002 and CLM-004 remain unsupported; SUB-001 and SUB-002 remained unanswered."
                ),
                "sub_question_summaries": {
                    "SUB-001": "SUB-001 remained unanswered with zero retrieved claims.",
                    "SUB-002": "SUB-002 remained unanswered with zero retrieved claims.",
                    "SUB-003": "CLM-003 supported [SRC-001, SRC-002]; CLM-001 partially supported [SRC-001]; CLM-002 and CLM-004 unsupported.",
                },
            },
        ]
    )
    report_ok = ReportSynthesizer(qwen_model=qwen_retry, use_mock=False).synthesize(
        query, sub_qs, claims, sources=sources
    )
    assert qwen_retry.calls == 2
    assert report_ok.synthesis_mode == "qwen"
    assert "[SRC-001, SRC-002]" in report_ok.direct_answer

    # Case B: hallucinated SRC-999 inside direct_answer -> rejected and falls back cleanly
    bad_src_payload = {
        "direct_answer": "REST APIs use HTTP methods [SRC-999]. SUB-001 and SUB-002 remain unanswered.",
        "executive_summary": (
            "CLM-003 is supported and CLM-001 is partially supported; CLM-002 and CLM-004 remain unsupported."
        ),
        "sub_question_summaries": {
            "SUB-001": "SUB-001 remained unanswered.",
            "SUB-002": "SUB-002 remained unanswered.",
            "SUB-003": "CLM-003 supported; CLM-001 partially supported; CLM-002 and CLM-004 unsupported.",
        },
    }
    qwen_bad_src = _SequenceQwen([bad_src_payload, bad_src_payload])
    report_fb = ReportSynthesizer(qwen_model=qwen_bad_src, use_mock=False).synthesize(
        query, sub_qs, claims, sources=sources
    )
    assert report_fb.synthesis_mode == "deterministic_fallback"
    assert "SRC-999" not in report_fb.direct_answer
    assert "SRC-999" not in report_fb.cited_source_ids
    assert all(vf.supporting_source_ids != ["SRC-999"] for vf in report_fb.verified_findings)
    assert any("CitationGroundingError" in lim and "SRC-999" in lim for lim in report_fb.limitations)


def test_empty_retrieval_synchronizes_json_formatted_report_markdown_and_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    On empty_retrieval in FactForgePipeline.run_from_query, report.json's
    synthesized_report.formatted_report (and direct_answer/limitations/unanswered_questions)
    must match the overridden final state rendered in report.md and report.pdf.
    """

    class _NoOpFilter:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def filter_independent_sources(
            self, sources: List[Dict[str, Any]], threshold: float = 0.90
        ) -> List[Dict[str, Any]]:
            return list(sources)

    class _EmptySearcher:
        def __init__(self) -> None:
            self.last_search_status: str = "idle"
            self.last_search_error: Optional[str] = None
            self.search_events: List[Dict[str, Any]] = []

        def clean_search_query(self, query: str) -> str:
            return query.strip()

        def search_and_scrape(
            self,
            sub_question: str,
            n: int = 5,
            start_index: int = 1,
            sub_question_id: Optional[str] = None,
        ) -> List[Source]:
            self.last_search_status = "timeout"
            self.last_search_error = "Simulated search timeout"
            return []

    monkeypatch.setattr("src.verification.claim_verifier.SourceIndependenceFilter", _NoOpFilter)
    pipeline = FactForgePipeline.from_config(use_mock=True)
    agent = ResearchAgent(llm_client=MockLLMClient(), searcher=_EmptySearcher())

    query = "What year was GraphQL XYZ999 released?"
    result = pipeline.run_from_query(query, research_agent=agent, use_mock=True)

    assert result.summary["empty_retrieval"] is True
    assert result.synthesized_report is not None

    exported = ReportExporter.export(result, report_dir=tmp_path, generate_pdf=True)
    md_text = Path(exported["markdown_path"]).read_text(encoding="utf-8")
    json_payload = json.loads(Path(exported["json_path"]).read_text(encoding="utf-8"))
    pdf_path = Path(exported["pdf_path"])
    assert pdf_path.exists()

    sr = json_payload["synthesized_report"]
    fmt = sr["formatted_report"]

    # JSON formatted_report reflects post-override empty_retrieval state (not stale pre-override summary)
    assert sr["executive_summary"] == (
        f"Verification incomplete for '{query}': ResearchAgent returned no usable sources or claims."
    )
    assert sr["executive_summary"] in fmt
    assert sr["overall_verification_outcome"]["resolution_status"] == "incomplete"
    assert "Resolution Status:** incomplete" in fmt
    assert "Empty research retrieval: ResearchAgent returned 0 source(s) and 0 extracted claim(s)" in fmt
    assert "could not be established because no usable sources or verified claims were retrieved" in sr["direct_answer"].lower()
    assert sr["direct_answer"] in fmt
    assert sr["verified_findings"] == []
    assert any(u["category"] == "no_evidence_retrieved" for u in sr["unanswered_questions"])
    assert all("Search retrieval failed (timeout)." in u["reason"] for u in sr["unanswered_questions"])
    assert "Search retrieval failed (timeout)." in fmt

    # report.md and report.pdf match JSON direct_answer, 4 user-facing sections, and limitations
    for heading in (
        "## 2. Direct Answer",
        "## 3. Verified Findings",
        "## 4. Unanswered Questions",
        "## 5. Confidence and Limitations",
    ):
        assert heading in md_text
    assert sr["direct_answer"] in md_text
    assert "Search retrieval failed (timeout)." in md_text
    assert "not probabilities of factual correctness" in md_text

    doc = pymupdf.open(str(pdf_path))
    pdf_text = " ".join(
        unicodedata.normalize("NFKC", "\n".join(page.get_text("text") for page in doc)).split()
    )
    doc.close()
    for section in ("Direct Answer", "Verified Findings", "Unanswered Questions", "Confidence and Limitations"):
        assert section in pdf_text
    assert "could not be established because no usable sources or verified claims were retrieved" in pdf_text.lower()
    assert "Search retrieval failed (timeout)." in pdf_text
    assert "Empty research retrieval: ResearchAgent returned 0 source(s)" in pdf_text


def test_qwen_missing_subq_id_triggers_targeted_retry_and_deterministic_recovery() -> None:
    """
    1) Compact prompt lists required sub_question_summaries keys cleanly.
    2) Missing SUB-001 triggers corrective retry explicitly identifying ['SUB-001'].
    3) If retry fixes SUB-001, synthesis completes in 'qwen' mode.
    4) If retry still omits SUB-001 alongside grounded direct_answer + executive_summary,
       Python deterministically fills SUB-001 from grounded claims without weakening checks.
    """
    query, sources, sub_qs, claims = _rest_vs_graphql_fixture()

    missing_sub3_attempt1 = {
        "direct_answer": (
            "REST APIs use HTTP methods like GET, POST, PUT, PATCH, and DELETE [SRC-001, SRC-002] "
            "and organize resources around separate endpoints [SRC-001]. "
            "SUB-001 and SUB-002 returned no evidence, and CLM-002 and CLM-004 remain unsupported."
        ),
        "executive_summary": (
            "CLM-003 is supported [SRC-001, SRC-002] and CLM-001 is partially supported [SRC-001]; "
            "CLM-002 and CLM-004 remain unsupported; SUB-001 and SUB-002 remained unanswered."
        ),
        "sub_question_summaries": {
            "SUB-001": "SUB-001 remained unanswered with zero retrieved claims.",
            "SUB-002": "SUB-002 remained unanswered with zero retrieved claims.",
        },
    }
    complete_attempt2 = {
        **missing_sub3_attempt1,
        "sub_question_summaries": {
            "SUB-001": "SUB-001 remained unanswered with zero retrieved claims.",
            "SUB-002": "SUB-002 remained unanswered with zero retrieved claims.",
            "SUB-003": "CLM-003 supported [SRC-001, SRC-002]; CLM-001 partially supported [SRC-001]; CLM-002 and CLM-004 unsupported.",
        },
    }

    # Case A: retry resolves missing SUB-003 cleanly
    qwen_retry_ok = _SequenceQwen([missing_sub3_attempt1, complete_attempt2])
    report_retry_ok = ReportSynthesizer(qwen_model=qwen_retry_ok, use_mock=False).synthesize(
        query, sub_qs, claims, sources=sources
    )
    assert qwen_retry_ok.calls == 2
    assert "REQUIRED KEYS IN sub_question_summaries" in qwen_retry_ok.prompts[0]
    assert "MISSING SUB-QUESTION KEY(S)" in qwen_retry_ok.prompts[1]
    assert "SUB-003" in qwen_retry_ok.prompts[1]
    assert report_retry_ok.synthesis_mode == "qwen"
    assert [r.sub_question_id for r in report_retry_ok.sub_question_reports] == ["SUB-001", "SUB-002", "SUB-003"]

    # Case B: retry still omits SUB-003 while direct_answer & executive_summary pass all safety checks
    qwen_recover = _SequenceQwen([missing_sub3_attempt1, missing_sub3_attempt1])
    report_recovered = ReportSynthesizer(qwen_model=qwen_recover, use_mock=False).synthesize(
        query, sub_qs, claims, sources=sources
    )
    assert qwen_recover.calls == 2
    assert report_recovered.synthesis_mode == "qwen"
    assert report_recovered.direct_answer == missing_sub3_attempt1["direct_answer"]
    sub3 = [r for r in report_recovered.sub_question_reports if r.sub_question_id == "SUB-003"][0]
    assert "CLM-003 [supported" in sub3.summary
    assert "CLM-002 [unsupported" in sub3.summary
    assert any("SUB-003" in lim and "deterministically filled" in lim for lim in report_recovered.limitations)
    assert "CLM-003 [supported" in report_recovered.formatted_report


def test_unsafe_or_invalid_qwen_output_refuses_recovery_and_uses_fallback() -> None:
    """
    When Qwen omits a key AND violates safety/grounding (missing SRC citations,
    unsupported fact narration, extra unknown SUB-* key, or empty map), safe recovery
    must refuse and fall back to deterministic_fallback.
    """
    query, sources, sub_qs, claims = _rest_vs_graphql_fixture()

    # Case 1: omits SUB-003 AND direct_answer narrates unsupported CLM-002 as fact without citations
    unsafe_missing = {
        "direct_answer": "GraphQL clients request specific fields through the GraphQL schema defined by operations.",
        "executive_summary": "CLM-003 supported; CLM-001 partially supported; CLM-002 and CLM-004 unsupported.",
        "sub_question_summaries": {
            "SUB-001": "SUB-001 remained unanswered.",
            "SUB-002": "SUB-002 remained unanswered.",
        },
    }
    report_unsafe = ReportSynthesizer(
        qwen_model=_SequenceQwen([unsafe_missing, unsafe_missing]), use_mock=False
    ).synthesize(query, sub_qs, claims, sources=sources)
    assert report_unsafe.synthesis_mode == "deterministic_fallback"
    assert "GraphQL clients request specific fields" not in report_unsafe.direct_answer

    # Case 2: empty sub_question_summaries {} cannot trigger recovery
    empty_map_payload = {
        "direct_answer": "REST uses HTTP methods [SRC-001, SRC-002].",
        "executive_summary": "CLM-003 supported; CLM-001 partially supported; CLM-002 and CLM-004 unsupported.",
        "sub_question_summaries": {},
    }
    report_empty = ReportSynthesizer(
        qwen_model=_SequenceQwen([empty_map_payload, empty_map_payload]), use_mock=False
    ).synthesize(query, sub_qs, claims, sources=sources)
    assert report_empty.synthesis_mode == "deterministic_fallback"

    # Case 3: unknown key SUB-999 cannot trigger recovery
    unknown_key_payload = {
        "direct_answer": "REST uses HTTP methods [SRC-001, SRC-002].",
        "executive_summary": "CLM-003 supported; CLM-001 partially supported; CLM-002 and CLM-004 unsupported.",
        "sub_question_summaries": {
            "SUB-001": "SUB-001 remained unanswered.",
            "SUB-999": "Hallucinated sub-question.",
        },
    }
    report_unknown = ReportSynthesizer(
        qwen_model=_SequenceQwen([unknown_key_payload, unknown_key_payload]), use_mock=False
    ).synthesize(query, sub_qs, claims, sources=sources)
    assert report_unknown.synthesis_mode == "deterministic_fallback"
    assert "SUB-999" not in report_unknown.direct_answer
    assert [r.sub_question_id for r in report_unknown.sub_question_reports] == ["SUB-001", "SUB-002", "SUB-003"]
    assert any("CitationGroundingError" in lim and "SUB-999" in lim for lim in report_unknown.limitations)


def test_concise_direct_answer_leads_with_findings_and_distinguishes_partial_and_unanswered() -> None:
    """
    Reproduce run_20261206_065549_81d2e0 structure and verify Direct Answer:
    - leads directly with supported finding + [SRC-*] citation (no boilerplate / CLM-* clutter),
    - clearly marks partially supported findings,
    - summarizes unanswered SUB-002..SUB-004 concisely by ID + short topic,
    - never fabricates developer recommendations.
    """
    sources = [
        {
            "source_id": "SRC-001",
            "url": "https://www.geeksforgeeks.org/graphql/graphql-vs-rest-which-is-better-for-apis/",
            "domain": "geeksforgeeks.org",
            "title": "REST vs GraphQL",
            "raw_text": "REST organizes endpoints around resources.",
            "published_date": "2024-01-08",
            "is_independent": True,
        },
        {
            "source_id": "SRC-002",
            "url": "https://aws.amazon.com/compare/the-difference-between-graphql-and-rest/",
            "domain": "aws.amazon.com",
            "title": "GraphQL vs REST API - AWS",
            "raw_text": "REST organizes API access around resources.",
            "published_date": "2026-11-17",
            "is_independent": True,
        },
        {
            "source_id": "SRC-901",
            "url": "https://www.pilecode.com/en/blog/graphql-vs-rest-api-guide",
            "domain": "pilecode.com",
            "title": "GraphQL vs REST",
            "raw_text": "GraphQL operations use schemas.",
            "published_date": "2026-06-03",
            "is_independent": True,
        },
    ]
    src_map = {s["source_id"]: s for s in sources}
    sub_qs = [
        {"sub_question_id": "SUB-001", "question_text": "What are the key differences between RESTful and GraphQL API designs?"},
        {"sub_question_id": "SUB-002", "question_text": "How do REST APIs compare to GraphQL in terms of scalability and performance?"},
        {"sub_question_id": "SUB-003", "question_text": "In what scenarios might a developer choose to use a REST API over GraphQL?"},
        {"sub_question_id": "SUB-004", "question_text": "What are the advantages of using GraphQL for data fetching compared to REST APIs?"},
    ]
    claims = [
        _make_claim(
            "CLM-001",
            "SUB-001",
            "REST organizes API access around resources, such as /users and /products/1.",
            "supported",
            supporting_sources=["SRC-001", "SRC-002"],
            source_meta=src_map,
        ),
        _make_claim(
            "CLM-002",
            "SUB-001",
            "GraphQL clients request fields through operations defined by the GraphQL schema.",
            "partially_supported",
            supporting_sources=["SRC-901"],
            source_meta=src_map,
        ),
        _make_claim(
            "CLM-003",
            "SUB-001",
            "GraphQL is an API query language defining remote request specifications.",
            "unsupported",
            unrelated_sources=["SRC-001"],
            source_meta=src_map,
        ),
    ]

    report = ReportSynthesizer(use_mock=True).synthesize(
        "What are the major differences between REST APIs and GraphQL, and when should developers use each?",
        sub_qs,
        claims,
        sources=sources,
    )

    da = report.direct_answer
    assert da.startswith("REST organizes API access around resources, such as /users and /products/1 [SRC-001, SRC-002].")
    assert "(CLM-001)" not in da
    assert "(CLM-002)" not in da
    assert "Partially supported evidence" in da
    assert "[SRC-901]" in da
    assert "remote request specifications" not in da
    assert "How do REST APIs compare to GraphQL in terms of scalability and performance?" not in da
    assert "In what scenarios might a developer choose to use a REST API over GraphQL?" not in da
    assert "SUB-002 (" in da
    assert "SUB-003 (" in da
    assert "SUB-004 (" in da
