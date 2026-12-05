"""Offline regression tests for Phase 11B evidence-window selection and synthesis consistency."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

import pytest

from src.orchestration import (
    ClaimLifecycleState,
    ConfidenceScorer,
    OrchestratedClaimResult,
    ReportSynthesizer,
)
from src.verification.claim_verifier import ClaimVerifier


class _StubFilter:
    """Offline stub avoiding SentenceTransformer / HuggingFace calls."""

    model_name = "stub-minilm"

    def filter_independent_sources(
        self, sources: List[Dict[str, Any]], threshold: float = 0.90
    ) -> List[Dict[str, Any]]:
        return list(sources)


def _make_partial_claim() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[OrchestratedClaimResult]]:
    sources = [
        {
            "source_id": "SRC-003",
            "url": "https://tecadmin.net/software/postgresql/16/",
            "domain": "tecadmin.net",
            "title": "PostgreSQL 16 End of Life Date & Support Status",
        }
    ]
    sub_qs = [
        {
            "sub_question_id": "SUB-001",
            "question_text": "What is the release date of PostgreSQL 16?",
        }
    ]
    conf = ConfidenceScorer().score(
        {
            "claim_id": "CLM-001",
            "claim_text": "PostgreSQL 16 was released on September 14, 2023.",
            "confidence_at_retrieval": 0.95,
        },
        supporting_sources=["SRC-003"],
        source_metadata={"SRC-003": sources[0]},
        effective_status="partially_supported",
        reference_date=date(2026, 12, 5),
    )
    claim = OrchestratedClaimResult(
        claim_id="CLM-001",
        sub_question_id="SUB-001",
        claim_text="PostgreSQL 16 was released on September 14, 2023.",
        origin_source_id="SRC-001",
        alternate_origin_source_ids=["SRC-002", "SRC-003"],
        final_state=ClaimLifecycleState.VERIFIED_PARTIAL,
        effective_status="partially_supported",
        supporting_sources=["SRC-003"],
        unrelated_sources=["SRC-001", "SRC-002"],
        confidence=conf,
    )
    return sources, sub_qs, [claim]


def test_opening_release_date_evidence_survives_in_long_document() -> None:
    claim = "PostgreSQL 16 was released on September 14, 2023."
    lead_paragraph = (
        "September 14, 2023 - The PostgreSQL Global Development Group today announced "
        "the release of PostgreSQL 16, the latest version of the open source database."
    )
    high_overlap_body = (
        "PostgreSQL 16 release highlights include SQL/JSON constructors, logical replication "
        "improvements, and parallelized full joins for large analytical workloads. "
        * 25
    )
    # Test both plain lead and lead preceded by a navigation line
    for prefix in ("", "On this page\n\n"):
        long_doc = f"{prefix}{lead_paragraph}\n\n{high_overlap_body}"
        assert len(long_doc) > ClaimVerifier._MAX_PROMPT_EVIDENCE_CHARS

        selected = ClaimVerifier._select_focused_evidence_windows(claim, long_doc)
        assert len(selected) <= ClaimVerifier._MAX_PROMPT_EVIDENCE_CHARS
        assert "September 14, 2023" in selected
        assert "PostgreSQL 16" in selected


def test_short_date_header_block_retains_neighboring_entity_context() -> None:
    claim = "PostgreSQL 16 was released on September 14, 2023."
    intro = "General database documentation overview covering SQL syntax and client tooling.\n" * 12
    entity_header = "PostgreSQL 16.0 Official Documentation Summary"
    short_dateline = "Release date: 2023-09-14"
    trailing_noise = (
        "This release note appendix catalogs minor optimizer statistics flags, "
        "memory accounting parameters, and WAL archiving metrics across servers.\n"
        * 25
    )
    long_doc = f"{intro}\n{entity_header}\n\n{short_dateline}\n\n{trailing_noise}"
    assert len(long_doc) > ClaimVerifier._MAX_PROMPT_EVIDENCE_CHARS

    selected = ClaimVerifier._select_focused_evidence_windows(claim, long_doc)
    assert len(selected) <= ClaimVerifier._MAX_PROMPT_EVIDENCE_CHARS
    assert short_dateline in selected
    assert entity_header in selected


def test_oversized_relevant_block_is_split_not_silently_discarded() -> None:
    claim = "PostgreSQL 16 was released on September 14, 2023."
    short_intro = "PostgreSQL documentation covers transactional storage and concurrency guarantees.\n" * 6
    oversized_filler = (
        "Detailed configuration parameter reference notes for checkpoint timeouts, background writer intervals, "
        "shared buffer sizing, and autovacuum cost limits in production clusters. "
        * 14
    )
    target_sentence = "PostgreSQL 16 was officially released on 2023-09-14 worldwide."
    oversized_single_line = f"{oversized_filler}{target_sentence} {oversized_filler}"
    assert len(oversized_single_line) > 2000

    long_doc = f"{short_intro}\n\n{oversized_single_line}"
    selected = ClaimVerifier._select_focused_evidence_windows(claim, long_doc)
    assert len(selected) <= ClaimVerifier._MAX_PROMPT_EVIDENCE_CHARS
    assert "2023-09-14" in selected


def test_focused_evidence_always_within_configured_character_budget() -> None:
    claim = "PostgreSQL 16 improves logical replication performance."
    huge_doc = "\n\n".join(
        f"Section {i}: PostgreSQL 16 logical replication and vacuum freezing details for table {i}. " * 4
        for i in range(40)
    )
    selected_default = ClaimVerifier._select_focused_evidence_windows(claim, huge_doc)
    selected_custom = ClaimVerifier._select_focused_evidence_windows(claim, huge_doc, max_chars=1200)

    assert len(selected_default) <= ClaimVerifier._MAX_PROMPT_EVIDENCE_CHARS
    assert len(selected_custom) <= 1200


def test_two_arg_verify_compatibility_and_metadata_quote_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.verification.claim_verifier.SourceIndependenceFilter", lambda _name: _StubFilter())

    class _RecordingQwen:
        def __init__(self, quote_to_return: str) -> None:
            self.quote_to_return = quote_to_return
            self.prompts: List[str] = []

        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 240) -> Dict[str, Any]:
            self.prompts.append(user_prompt)
            return {
                "verdict": "SUPPORTED",
                "reasoning": "Confirmed by evidence.",
                "evidence_quote": self.quote_to_return,
            }

    # Two-argument verify(claim_text, evidence_text) works unchanged
    qwen_ok = _RecordingQwen("PostgreSQL 16 supports ACID transactions.")
    verifier_ok = ClaimVerifier(qwen_ok)
    res_ok = verifier_ok.verify(
        "PostgreSQL 16 supports ACID transactions.",
        "PostgreSQL 16 supports ACID transactions.",
    )
    assert res_ok["verdict"] == "SUPPORTED"
    assert verifier_ok.evaluate_entailment(
        {"claim_text": "PostgreSQL 16 supports ACID transactions."},
        {"raw_text": "PostgreSQL 16 supports ACID transactions."},
    )["relation"] == "support"
    assert verifier_ok.cache_hits == 1

    # Title-only quote must still fail verbatim validation against raw_text
    qwen_meta_only = _RecordingQwen("PostgreSQL 16 Official Release Announcement")
    verifier_meta = ClaimVerifier(qwen_meta_only)
    with pytest.raises(ValueError, match="quotation not found"):
        verifier_meta.evaluate_entailment(
            {"claim_text": "PostgreSQL 16 was announced officially."},
            {
                "title": "PostgreSQL 16 Official Release Announcement",
                "raw_text": "The latest database release includes performance improvements.",
            },
        )
    assert "SOURCE TITLE" in qwen_meta_only.prompts[0]


@pytest.mark.parametrize(
    "bad_phrase",
    [
        "No verified claims available.",
        "No claims available.",
        "Zero verified claims.",
        "No claims were found.",
    ],
)
def test_synthesizer_rejects_false_no_claims_assertions_and_falls_back(bad_phrase: str) -> None:
    sources, sub_qs, claims = _make_partial_claim()

    class _FalseNoClaimsQwen:
        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            return {
                "executive_summary": "CLM-001 states PostgreSQL 16 was released on September 14, 2023.",
                "sub_question_reports": [
                    {
                        "sub_question_id": "SUB-001",
                        "summary": "SRC-003 supports CLM-001 on PostgreSQL 16 release date.",
                        "supporting_source_ids": ["SRC-003"],
                        "contradicting_source_ids": [],
                        "cited_source_ids": ["SRC-003"],
                    }
                ],
                "unresolved_conflicts": [],
                "cited_source_ids": ["SRC-003"],
                "limitations": [bad_phrase],
            }

    report = ReportSynthesizer(qwen_model=_FalseNoClaimsQwen(), use_mock=False).synthesize(
        "What is the release date of PostgreSQL 16?",
        sub_qs,
        claims,
        sources=sources,
    )
    assert report.synthesis_mode == "deterministic_fallback"
    assert not any(bad_phrase.lower() in lim.lower() for lim in report.limitations)
    assert report.cited_source_ids == ["SRC-003"]
    assert report.overall_confidence == claims[0].confidence.score
    assert report.overall_verification_outcome["status_counts"]["partially_supported"] == 1
    assert report.sub_question_reports[0].overall_status == "partially_supported"
    assert "1 claim(s) evaluated" in report.executive_summary
    assert "partially_supported=1" in report.executive_summary
    assert "CLM-001" in report.sub_question_reports[0].summary


def test_synthesizer_rejects_no_claims_in_exec_summary_and_subq_summary() -> None:
    sources, sub_qs, claims = _make_partial_claim()

    class _BadExecSummaryQwen:
        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            return {
                "executive_summary": "Zero verified claims exist for this query.",
                "sub_question_reports": [
                    {
                        "sub_question_id": "SUB-001",
                        "summary": "SRC-003 supports CLM-001.",
                        "supporting_source_ids": ["SRC-003"],
                        "contradicting_source_ids": [],
                        "cited_source_ids": ["SRC-003"],
                    }
                ],
                "unresolved_conflicts": [],
                "cited_source_ids": ["SRC-003"],
                "limitations": [],
            }

    rep1 = ReportSynthesizer(qwen_model=_BadExecSummaryQwen(), use_mock=False).synthesize(
        "What is the release date of PostgreSQL 16?", sub_qs, claims, sources=sources
    )
    assert rep1.synthesis_mode == "deterministic_fallback"

    class _BadSubqSummaryQwen:
        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            return {
                "executive_summary": "CLM-001 is partially supported.",
                "sub_question_reports": [
                    {
                        "sub_question_id": "SUB-001",
                        "summary": "No claims available for SUB-001.",
                        "supporting_source_ids": ["SRC-003"],
                        "contradicting_source_ids": [],
                        "cited_source_ids": ["SRC-003"],
                    }
                ],
                "unresolved_conflicts": [],
                "cited_source_ids": ["SRC-003"],
                "limitations": [],
            }

    rep2 = ReportSynthesizer(qwen_model=_BadSubqSummaryQwen(), use_mock=False).synthesize(
        "What is the release date of PostgreSQL 16?", sub_qs, claims, sources=sources
    )
    assert rep2.synthesis_mode == "deterministic_fallback"


def test_synthesizer_allows_legitimate_insufficient_evidence_statement() -> None:
    sources, sub_qs, claims = _make_partial_claim()

    class _ValidInsufficientNoteQwen:
        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            return {
                "executive_summary": (
                    "CLM-001 is partially supported by SRC-003, while other sources "
                    "had insufficient evidence for corroboration."
                ),
                "sub_question_reports": [
                    {
                        "sub_question_id": "SUB-001",
                        "summary": "SRC-003 confirms CLM-001; additional sources had insufficient evidence.",
                        "supporting_source_ids": ["SRC-003"],
                        "contradicting_source_ids": [],
                        "cited_source_ids": ["SRC-003"],
                    }
                ],
                "unresolved_conflicts": [],
                "cited_source_ids": ["SRC-003"],
                "limitations": ["Two candidate sources lacked sufficient evidence to corroborate CLM-001."],
            }

    report = ReportSynthesizer(qwen_model=_ValidInsufficientNoteQwen(), use_mock=False).synthesize(
        "What is the release date of PostgreSQL 16?",
        sub_qs,
        claims,
        sources=sources,
    )
    assert report.synthesis_mode == "qwen"
    assert report.cited_source_ids == ["SRC-003"]


def test_no_claims_prompt_hint_only_included_when_unanswered_subquestions_exist() -> None:
    sources, sub_qs, claims = _make_partial_claim()

    class _PromptSpyQwen:
        def __init__(self) -> None:
            self.user_prompts: List[str] = []

        def generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1024) -> Dict[str, Any]:
            self.user_prompts.append(user_prompt)
            return {
                "executive_summary": "CLM-001 is partially supported by SRC-003.",
                "sub_question_reports": [
                    {
                        "sub_question_id": sq["sub_question_id"],
                        "summary": "Summary.",
                        "supporting_source_ids": ["SRC-003"] if sq["sub_question_id"] == "SUB-001" else [],
                        "contradicting_source_ids": [],
                        "cited_source_ids": ["SRC-003"] if sq["sub_question_id"] == "SUB-001" else [],
                    }
                    for sq in active_sqs
                ],
                "unresolved_conflicts": [],
                "cited_source_ids": ["SRC-003"],
                "limitations": [],
            }

    spy = _PromptSpyQwen()
    active_sqs = sub_qs
    ReportSynthesizer(qwen_model=spy, use_mock=False).synthesize(
        "What is the release date of PostgreSQL 16?",
        sub_qs,
        claims,
        sources=sources,
    )
    assert "no_claims" not in spy.user_prompts[0]
    assert "1 verified claim(s) ARE present" in spy.user_prompts[0]

    sub_qs_with_empty = sub_qs + [
        {"sub_question_id": "SUB-002", "question_text": "What is the license?"}
    ]
    active_sqs = sub_qs_with_empty
    ReportSynthesizer(qwen_model=spy, use_mock=False).synthesize(
        "What is the release date of PostgreSQL 16?",
        sub_qs_with_empty,
        claims,
        sources=sources,
    )
    assert "no_claims" in spy.user_prompts[1]
