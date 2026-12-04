from __future__ import annotations

from datetime import date

import pytest

from src.orchestration import ConfidenceScorer


REF_DATE = date(2026, 12, 4)


def _src(
    sid: str,
    domain: str = "postgresql.org",
    published_date: str | None = "2026-06-01",
    url: str = "https://example.org",
) -> dict:
    item = {
        "source_id": sid,
        "url": url,
        "domain": domain,
        "title": f"Title {sid}",
        "raw_text": f"Passage {sid}",
    }
    if published_date is not None:
        item["published_date"] = published_date
    return item


def _claim(cid: str = "CLM-1", retrieval: float | None = 0.95) -> dict:
    c = {
        "claim_id": cid,
        "sub_question_id": "SUB-1",
        "source_id": "SRC-1",
        "claim_text": "PostgreSQL 16 improves vacuum performance.",
        "exact_quote": "PostgreSQL 16 improves vacuum performance.",
    }
    if retrieval is not None:
        c["confidence_at_retrieval"] = retrieval
    return c


def test_supported_claim_with_independent_domains_scores_high():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(retrieval=0.95),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
            _src("SRC-2", domain="ietf.org", published_date="2026-05-01"),
        ],
        contradicting_sources=[],
        unrelated_sources=[],
        effective_status="supported",
        reference_date=REF_DATE,
    )

    # raw = 0.40*0.85 + 0.20*0.85 + 0.20*0.90 + 0.10*1.00 + 0.10*0.95 = 0.885
    assert res.score == pytest.approx(0.885)
    assert res.breakdown.source_agreement == 0.85
    assert res.label == "HIGH"
    assert res.breakdown.confidence_basis == "measured"
    assert res.breakdown.measured_weight_fraction == 1.0
    assert res.breakdown.fallback_weight_fraction == 0.0
    assert res.breakdown.missing_metadata_fields == []
    assert any("heuristic" in note.lower() for note in res.breakdown.notes)


def test_same_domain_sources_do_not_count_as_independent_corroboration():
    scorer = ConfidenceScorer()
    same_domain_res = scorer.score(
        _claim(retrieval=0.95),
        supporting_sources=[
            _src("SRC-1", domain="example.com", published_date="2026-06-01"),
            _src("SRC-2", domain="www.example.com", published_date="2026-06-01"),
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )
    indep_domain_res = scorer.score(
        _claim(retrieval=0.95),
        supporting_sources=[
            _src("SRC-1", domain="example.com", published_date="2026-06-01"),
            _src("SRC-2", domain="other.com", published_date="2026-06-01"),
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )

    assert same_domain_res.breakdown.source_agreement == 0.55
    assert same_domain_res.breakdown.independent_diversity == 0.50
    assert same_domain_res.score < indep_domain_res.score
    assert any("same domain" in n.lower() for n in same_domain_res.breakdown.notes)


def test_supporting_and_contradicting_evidence_capped_at_0_40_and_low():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(retrieval=0.95),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
            _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
        ],
        contradicting_sources=[_src("SRC-3", domain="vldb.org", published_date="2026-06-01")],
        effective_status="contradicted",
        reference_date=REF_DATE,
    )

    assert res.score <= 0.40
    assert res.label == "LOW"
    assert res.breakdown.contradiction_penalty == 0.25
    assert res.breakdown.applied_cap == 0.40


def test_zero_supporting_with_contradicting_evidence_capped_and_low():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(retrieval=0.90),
        supporting_sources=[],
        contradicting_sources=[
            _src("SRC-1", domain="ietf.org", published_date="2026-06-01"),
            _src("SRC-2", domain="mozilla.org", published_date="2026-06-01"),
        ],
        effective_status="contradicted",
        reference_date=REF_DATE,
    )

    assert res.breakdown.source_agreement == 0.0
    assert res.score == 0.0
    assert res.score <= 0.40
    assert res.label == "LOW"


def test_unsupported_claim_with_no_corroboration_capped_at_0_25_and_low():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(retrieval=1.0),
        supporting_sources=[],
        contradicting_sources=[],
        unrelated_sources=[_src("SRC-1", domain="postgresql.org", published_date="2026-06-01")],
        effective_status="unsupported",
        reference_date=REF_DATE,
    )

    assert res.breakdown.source_agreement == 0.0
    assert res.score <= 0.25
    assert res.label == "LOW"
    assert res.breakdown.applied_cap == 0.25


def test_partially_supported_claim_capped_at_0_70_and_never_high():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(retrieval=1.0),
        supporting_sources=[_src("SRC-1", domain="ietf.org", published_date="2026-10-01")],
        effective_status="partially_supported",
        reference_date=REF_DATE,
    )

    # raw = 0.40*0.55 + 0.20*0.50 + 0.20*0.90 + 0.10*1.00 + 0.10*1.00 = 0.70
    assert res.score <= 0.70
    assert res.label == "MEDIUM"
    assert res.breakdown.applied_cap == 0.70


def test_failed_and_validation_failed_claims_score_zero_and_low():
    scorer = ConfidenceScorer()
    for status in ("failed", "validation_failed"):
        res = scorer.score(
            _claim(retrieval=0.95),
            supporting_sources=[
                _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
                _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
            ],
            effective_status=status,
            reference_date=REF_DATE,
        )
        assert res.score == 0.0
        assert res.label == "LOW"
        assert res.breakdown.applied_cap == 0.0


def test_missing_publication_dates_tracked_and_use_neutral_fallback():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(retrieval=0.90),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date=None),
            _src("SRC-2", domain="ietf.org", published_date="not-a-date"),
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )

    assert res.breakdown.recency == 0.50
    assert "SRC-1.published_date" in res.breakdown.missing_metadata_fields
    assert "SRC-2.published_date" in res.breakdown.missing_metadata_fields
    assert "recency" in res.breakdown.fallback_parameters
    assert res.breakdown.fallback_weight_fraction == pytest.approx(0.10)
    assert res.breakdown.measured_weight_fraction == pytest.approx(0.90)
    assert res.breakdown.confidence_basis == "partial_fallback"


def test_missing_retrieval_confidence_tracked_and_uses_neutral_fallback():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(cid="CLM-9", retrieval=None),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
            _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )

    assert res.breakdown.retrieval_signal == 0.50
    assert "CLM-9.confidence_at_retrieval" in res.breakdown.missing_metadata_fields
    assert "retrieval_signal" in res.breakdown.fallback_parameters
    assert res.breakdown.fallback_weight_fraction == pytest.approx(0.10)
    assert res.breakdown.confidence_basis == "partial_fallback"


def test_missing_domain_metadata_triggers_fallbacks_and_mostly_fallback_basis():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(cid="CLM-10", retrieval=None),
        supporting_sources=[
            _src("SRC-1", domain="", published_date=None),
            _src("SRC-2", domain="   ", published_date=None),
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )

    assert res.breakdown.independent_diversity == 0.50
    assert res.breakdown.source_authority_heuristic == 0.50
    assert res.breakdown.recency == 0.50
    assert res.breakdown.retrieval_signal == 0.50
    assert set(res.breakdown.fallback_parameters) == {
        "independent_diversity",
        "source_authority_heuristic",
        "recency",
        "retrieval_signal",
    }
    assert res.breakdown.fallback_weight_fraction == pytest.approx(0.60)
    assert res.breakdown.measured_weight_fraction == pytest.approx(0.40)
    assert res.breakdown.confidence_basis == "mostly_fallback"


def test_evaluation_error_and_retry_penalties_reduce_confidence():
    scorer = ConfidenceScorer()
    base = scorer.score(
        _claim(retrieval=0.95),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
            _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )
    with_retries = scorer.score(
        _claim(retrieval=0.95),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
            _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
        ],
        dispatched_retries=2,
        effective_status="supported",
        reference_date=REF_DATE,
    )
    with_errors = scorer.score(
        _claim(retrieval=0.95),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
            _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
        ],
        evaluation_errors=[
            {"source_id": "SRC-X", "error": "Bad JSON"},
            {"source_id": "SRC-Y", "error": "Ungrounded quote"},
            {"source_id": "SRC-Z", "error": "Invalid verdict"},
            {"source_id": "SRC-W", "error": "Capped at 3 errors"},
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )

    assert with_retries.breakdown.retry_penalty == 0.10
    assert with_retries.score == pytest.approx(base.score - 0.10)
    assert with_errors.breakdown.error_penalty == 0.15
    assert with_errors.score == pytest.approx(base.score - 0.15)


def test_deterministic_repeated_calculations_and_bounds():
    scorer = ConfidenceScorer()
    claim = _claim(retrieval=5.0)  # out-of-range input should clamp cleanly
    sources = [
        _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
        _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
    ]

    first = scorer.score(
        claim,
        supporting_sources=sources,
        effective_status="supported",
        reference_date=REF_DATE,
    )
    second = scorer.score(
        claim,
        supporting_sources=sources,
        effective_status="supported",
        reference_date=REF_DATE,
    )

    assert first.model_dump() == second.model_dump()
    assert 0.0 <= first.score <= 1.0
    assert first.breakdown.retrieval_signal == 1.0

    # Extreme penalties still stay >= 0.0
    low_bound = scorer.score(
        _claim(retrieval=-2.0),
        supporting_sources=[],
        contradicting_sources=[_src("SRC-C", domain="x.com")],
        dispatched_retries=2,
        evaluation_errors=[{"error": "1"}, {"error": "2"}, {"error": "3"}],
        effective_status="contradicted",
        reference_date=REF_DATE,
    )
    assert low_bound.score == 0.0


def test_label_boundary_values_and_status_safeguards():
    assert ConfidenceScorer.label_for_score(0.75, "supported", 0) == "HIGH"
    assert ConfidenceScorer.label_for_score(0.7499, "supported", 0) == "MEDIUM"
    assert ConfidenceScorer.label_for_score(0.45, "partially_supported", 0) == "MEDIUM"
    assert ConfidenceScorer.label_for_score(0.4499, "partially_supported", 0) == "LOW"
    assert ConfidenceScorer.label_for_score(0.40, "contradicted", 1) == "LOW"

    # Safeguard prevents misleading MEDIUM/HIGH labels on contradicted/unsupported/failed claims
    assert ConfidenceScorer.label_for_score(0.80, "contradicted", 1) == "LOW"
    assert ConfidenceScorer.label_for_score(0.80, "unsupported", 0) == "LOW"
    assert ConfidenceScorer.label_for_score(0.80, "failed", 0) == "LOW"


def test_insufficient_evidence_sources_never_increase_confidence():
    scorer = ConfidenceScorer()
    without_unrelated = scorer.score(
        _claim(retrieval=0.90),
        supporting_sources=[_src("SRC-1", domain="sqlite.org", published_date="2026-05-01")],
        unrelated_sources=[],
        effective_status="partially_supported",
        reference_date=REF_DATE,
    )
    with_many_unrelated = scorer.score(
        _claim(retrieval=0.90),
        supporting_sources=[_src("SRC-1", domain="sqlite.org", published_date="2026-05-01")],
        unrelated_sources=[
            _src(f"SRC-U{i}", domain=f"u{i}.org", published_date="2026-06-01")
            for i in range(5)
        ],
        effective_status="partially_supported",
        reference_date=REF_DATE,
    )

    assert with_many_unrelated.score == without_unrelated.score
    assert with_many_unrelated.breakdown.insufficient_evidence_ratio == pytest.approx(5 / 6, abs=1e-4)
    assert any("INSUFFICIENT_EVIDENCE" in note for note in with_many_unrelated.breakdown.notes)


def test_score_accepts_source_id_strings_with_source_metadata_lookup():
    scorer = ConfidenceScorer()
    meta = {
        "SRC-1": _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
        "SRC-2": _src("SRC-2", domain="ietf.org", published_date="2023-01-01"),
    }
    res = scorer.score(
        _claim(retrieval=0.80),
        supporting_sources=["SRC-1", "SRC-2"],
        source_metadata=meta,
        effective_status="supported",
        reference_date=REF_DATE,
    )

    assert res.breakdown.confidence_basis == "measured"
    assert res.breakdown.source_agreement == 0.85
    assert res.breakdown.recency == pytest.approx(0.80)
    assert res.label == "HIGH"


def test_three_independent_supporting_sources_reach_max_agreement_and_diversity():
    scorer = ConfidenceScorer()
    res = scorer.score(
        _claim(retrieval=1.0),
        supporting_sources=[
            _src("SRC-1", domain="postgresql.org", published_date="2026-06-01"),
            _src("SRC-2", domain="ietf.org", published_date="2026-06-01"),
            _src("SRC-3", domain="vldb.org", published_date="2026-06-01"),
        ],
        effective_status="supported",
        reference_date=REF_DATE,
    )
    assert res.breakdown.source_agreement == 1.0
    assert res.breakdown.independent_diversity == 1.0
    assert res.score == pytest.approx(0.98)
    assert res.label == "HIGH"
