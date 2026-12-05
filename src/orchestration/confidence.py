from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

from .schemas import ConfidenceBreakdown, ConfidenceScore


class ConfidenceScorer:
    """
    Deterministic, explainable multi-parameter confidence scorer for FactForge claims.

    Formula:
        raw = 0.40 * A + 0.20 * D + 0.20 * U + 0.10 * R + 0.10 * Q

    Where:
        A = source agreement
        D = independent source diversity (unique domains)
        U = source authority heuristic (domain/TLD heuristic, NOT objective truth)
        R = source recency (from published_date)
        Q = retrieval confidence signal (from confidence_at_retrieval)
    """

    WEIGHT_AGREEMENT = 0.40
    WEIGHT_DIVERSITY = 0.20
    WEIGHT_AUTHORITY = 0.20
    WEIGHT_RECENCY = 0.10
    WEIGHT_RETRIEVAL = 0.10

    HIGH_THRESHOLD = 0.75
    MEDIUM_THRESHOLD = 0.45

    CAP_FAILED = 0.00
    CAP_UNSUPPORTED = 0.25
    CAP_CONTRADICTED = 0.40
    CAP_PARTIAL = 0.70

    NEUTRAL_FALLBACK = 0.50

    HIGH_AUTHORITY_DOMAINS = frozenset(
        {
            "ietf.org",
            "w3.org",
            "vldb.org",
            "arxiv.org",
            "acm.org",
            "ieee.org",
            "python.org",
            "docs.python.org",
            "peps.python.org",
            "postgresql.org",
            "nih.gov",
            "cdc.gov",
            "nasa.gov",
        }
    )
    MEDIUM_HIGH_AUTHORITY_DOMAINS = frozenset(
        {
            "mongodb.com",
            "mozilla.org",
            "developer.mozilla.org",
            "kubernetes.io",
            "sqlite.org",
            "graphql.org",
        }
    )

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @classmethod
    def label_for_score(
        cls,
        score: float,
        effective_status: str = "supported",
        contradicting_count: int = 0,
    ) -> Literal["HIGH", "MEDIUM", "LOW"]:
        if (
            effective_status in ("contradicted", "unsupported", "failed", "validation_failed")
            or contradicting_count > 0
        ):
            return "LOW"
        if score >= cls.HIGH_THRESHOLD:
            return "HIGH"
        if score >= cls.MEDIUM_THRESHOLD:
            return "MEDIUM"
        return "LOW"

    @classmethod
    def _normalize_sources(
        cls,
        items: Iterable[Any],
        source_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        meta_map = source_metadata or {}
        for idx, item in enumerate(items):
            if isinstance(item, str):
                sid = item.strip()
                merged = dict(meta_map.get(sid, {}))
                merged.setdefault("source_id", sid)
                normalized.append(merged)
            elif isinstance(item, dict):
                sid = str(item.get("source_id", f"UNKNOWN-{idx}")).strip()
                merged = dict(meta_map.get(sid, {}))
                merged.update(item)
                merged.setdefault("source_id", sid)
                normalized.append(merged)
        return normalized

    @classmethod
    def _authority_heuristic(cls, domain: str) -> float:
        dom = domain.strip().lower().lstrip(".")
        if dom.startswith("www."):
            dom = dom[4:]
        if (
            dom in cls.HIGH_AUTHORITY_DOMAINS
            or dom.endswith(".gov")
            or dom.endswith(".mil")
            or dom.endswith(".edu")
            or dom.endswith(".ac.uk")
            or dom.endswith(".edu.in")
        ):
            return 0.90
        if dom in cls.MEDIUM_HIGH_AUTHORITY_DOMAINS or dom.endswith(".org"):
            return 0.75
        return 0.55

    @staticmethod
    def _parse_date(raw_date: Any) -> Optional[date]:
        if not isinstance(raw_date, str) or not raw_date.strip():
            return None
        text = raw_date.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            if "T" in text or " " in text:
                return datetime.fromisoformat(text).date()
            return date.fromisoformat(text)
        except ValueError:
            return None

    @staticmethod
    def _recency_score(published: date, reference: date) -> float:
        age_days = max(0, (reference - published).days)
        if age_days <= 365:
            return 1.00
        if age_days <= 1095:
            return 0.80
        if age_days <= 1825:
            return 0.60
        return 0.40

    def score(
        self,
        claim: Dict[str, Any],
        evidence: Optional[Dict[str, Any]] = None,
        *,
        supporting_sources: Optional[List[Any]] = None,
        contradicting_sources: Optional[List[Any]] = None,
        unrelated_sources: Optional[List[Any]] = None,
        source_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
        dispatched_retries: int = 0,
        evaluation_errors: Optional[List[Dict[str, Any]]] = None,
        effective_status: str = "unsupported",
        reference_date: Optional[date | datetime] = None,
    ) -> ConfidenceScore:
        claim_id = str(claim.get("claim_id", "UNKNOWN")).strip() or "UNKNOWN"
        ev = evidence or {}

        sup_list = self._normalize_sources(
            supporting_sources if supporting_sources is not None else ev.get("supporting_sources", []),
            source_metadata,
        )
        con_list = self._normalize_sources(
            contradicting_sources if contradicting_sources is not None else ev.get("contradicting_sources", []),
            source_metadata,
        )
        unrel_list = self._normalize_sources(
            unrelated_sources if unrelated_sources is not None else ev.get("unrelated_sources", []),
            source_metadata,
        )
        errors = (
            evaluation_errors
            if evaluation_errors is not None
            else ev.get("evaluation_errors", [])
        )

        if isinstance(reference_date, datetime):
            ref_date = reference_date.date()
        elif isinstance(reference_date, date):
            ref_date = reference_date
        else:
            ref_date = datetime.now(timezone.utc).date()

        missing_metadata_fields: List[str] = []
        fallback_parameters: List[str] = []
        notes: List[str] = [
            "source_authority_heuristic uses domain/TLD rules as a proxy heuristic, not an objective measure of truth."
        ]
        fallback_weight = 0.0

        n_sup = len(sup_list)
        n_con = len(con_list)
        n_unrel = len(unrel_list)
        total_eval = n_sup + n_con + n_unrel
        insufficient_ratio = round(n_unrel / total_eval, 4) if total_eval > 0 else 0.0
        if n_unrel > 0:
            notes.append(
                f"{n_unrel} INSUFFICIENT_EVIDENCE/unrelated source(s) excluded from corroboration and authority calculations."
            )

        # Exclude explicitly non-independent duplicate sources when multiple supporting sources exist
        flagged_non_indep = [
            src for src in sup_list if src.get("is_independent", True) is False
        ]
        if len(flagged_non_indep) > 0 and len(sup_list) > len(flagged_non_indep):
            independent_sup_list = [
                src for src in sup_list if src.get("is_independent", True) is not False
            ]
            notes.append(
                "Non-independent duplicate supporting source(s) excluded from independent corroboration counts."
            )
        else:
            independent_sup_list = list(sup_list)

        # Extract normalized domains from independent supporting sources
        known_supporting_domains: List[str] = []
        missing_domain_count = 0
        for src in independent_sup_list:
            sid = str(src.get("source_id", "UNKNOWN"))
            raw_dom = src.get("domain")
            if isinstance(raw_dom, str) and raw_dom.strip():
                dom = raw_dom.strip().lower()
                if dom.startswith("www."):
                    dom = dom[4:]
                known_supporting_domains.append(dom)
            else:
                missing_domain_count += 1
                missing_metadata_fields.append(f"{sid}.domain")

        unique_domains = sorted(set(known_supporting_domains))
        if len(independent_sup_list) > 1 and len(unique_domains) < len(known_supporting_domains):
            notes.append(
                "Multiple supporting sources share the same domain and are counted once for independent corroboration."
            )

        # 1. Source Agreement (A, 0.40) - deduplicated by independent domain
        if len(independent_sup_list) == 0:
            eff_sup = 0
            agreement = 0.0
        else:
            eff_sup = len(unique_domains) if unique_domains else 1
            if eff_sup == 1:
                base_agree = 0.55
            else:
                base_agree = min(1.0, 0.70 + 0.15 * (eff_sup - 1))
            if n_con > 0:
                agreement = base_agree * (eff_sup / (eff_sup + 2 * n_con))
            else:
                agreement = base_agree

        n_corrob_sup = len(independent_sup_list)

        # 2. Independent Diversity (D, 0.20)
        if n_corrob_sup == 0:
            diversity = 0.0
        elif not unique_domains:
            diversity = self.NEUTRAL_FALLBACK
            fallback_parameters.append("independent_diversity")
            fallback_weight += self.WEIGHT_DIVERSITY
        else:
            u_count = len(unique_domains)
            if u_count == 1:
                diversity = 0.50
            elif u_count == 2:
                diversity = 0.85
            else:
                diversity = 1.00

        # 3. Source Authority Heuristic (U, 0.20)
        if n_corrob_sup == 0:
            authority = 0.0
        else:
            auth_scores: List[float] = []
            for src in independent_sup_list:
                raw_dom = src.get("domain")
                if isinstance(raw_dom, str) and raw_dom.strip():
                    auth_scores.append(self._authority_heuristic(raw_dom))
                else:
                    auth_scores.append(self.NEUTRAL_FALLBACK)
            authority = sum(auth_scores) / n_corrob_sup
            if missing_domain_count > 0:
                fallback_parameters.append("source_authority_heuristic")
                fallback_weight += self.WEIGHT_AUTHORITY * (missing_domain_count / n_corrob_sup)

        # 4. Source Recency (R, 0.10)
        if n_corrob_sup == 0:
            recency = 0.0
        else:
            recency_scores: List[float] = []
            missing_recency = 0
            for src in independent_sup_list:
                sid = str(src.get("source_id", "UNKNOWN"))
                parsed = self._parse_date(src.get("published_date"))
                if parsed is not None:
                    recency_scores.append(self._recency_score(parsed, ref_date))
                else:
                    missing_recency += 1
                    missing_metadata_fields.append(f"{sid}.published_date")
                    recency_scores.append(self.NEUTRAL_FALLBACK)
            recency = sum(recency_scores) / n_corrob_sup
            if missing_recency > 0:
                fallback_parameters.append("recency")
                fallback_weight += self.WEIGHT_RECENCY * (missing_recency / n_corrob_sup)

        # 5. Retrieval Confidence Signal (Q, 0.10)
        raw_ret = claim.get("confidence_at_retrieval")
        if isinstance(raw_ret, (int, float)) and not isinstance(raw_ret, bool):
            retrieval = self._clamp(float(raw_ret))
        else:
            retrieval = self.NEUTRAL_FALLBACK
            missing_metadata_fields.append(f"{claim_id}.confidence_at_retrieval")
            fallback_parameters.append("retrieval_signal")
            fallback_weight += self.WEIGHT_RETRIEVAL

        raw_weighted = self._clamp(
            self.WEIGHT_AGREEMENT * agreement
            + self.WEIGHT_DIVERSITY * diversity
            + self.WEIGHT_AUTHORITY * authority
            + self.WEIGHT_RECENCY * recency
            + self.WEIGHT_RETRIEVAL * retrieval
        )

        # Penalties
        contradiction_penalty = 0.25 if n_con > 0 else 0.0
        retry_penalty = min(0.10, 0.05 * max(0, int(dispatched_retries)))
        error_penalty = min(0.15, 0.05 * min(len(errors), 3))

        penalized = self._clamp(
            raw_weighted - contradiction_penalty - retry_penalty - error_penalty
        )

        # Status safeguards and caps
        applied_cap: Optional[float] = None
        if effective_status in ("failed", "validation_failed"):
            applied_cap = self.CAP_FAILED
            final_score = self.CAP_FAILED
        elif effective_status == "contradicted" or n_con > 0:
            applied_cap = self.CAP_CONTRADICTED
            final_score = min(penalized, self.CAP_CONTRADICTED)
        elif effective_status == "unsupported":
            applied_cap = self.CAP_UNSUPPORTED
            final_score = min(penalized, self.CAP_UNSUPPORTED)
        elif effective_status == "partially_supported":
            applied_cap = self.CAP_PARTIAL
            final_score = min(penalized, self.CAP_PARTIAL)
        else:
            final_score = penalized

        final_score = round(self._clamp(final_score), 4)
        fallback_fraction = round(self._clamp(fallback_weight), 4)
        measured_fraction = round(self._clamp(1.0 - fallback_fraction), 4)

        if fallback_fraction == 0.0:
            basis: Literal["measured", "partial_fallback", "mostly_fallback"] = "measured"
        elif fallback_fraction <= 0.30:
            basis = "partial_fallback"
        else:
            basis = "mostly_fallback"

        label = self.label_for_score(
            final_score,
            effective_status=effective_status,
            contradicting_count=n_con,
        )

        breakdown = ConfidenceBreakdown(
            source_agreement=round(self._clamp(agreement), 4),
            independent_diversity=round(self._clamp(diversity), 4),
            source_authority_heuristic=round(self._clamp(authority), 4),
            recency=round(self._clamp(recency), 4),
            retrieval_signal=round(self._clamp(retrieval), 4),
            insufficient_evidence_ratio=insufficient_ratio,
            contradiction_penalty=round(contradiction_penalty, 4),
            retry_penalty=round(retry_penalty, 4),
            error_penalty=round(error_penalty, 4),
            raw_weighted_score=round(raw_weighted, 4),
            applied_cap=applied_cap,
            final_score=final_score,
            measured_weight_fraction=measured_fraction,
            fallback_weight_fraction=fallback_fraction,
            confidence_basis=basis,
            missing_metadata_fields=missing_metadata_fields,
            fallback_parameters=fallback_parameters,
            notes=notes,
        )

        return ConfidenceScore(
            claim_id=claim_id,
            score=final_score,
            label=label,
            breakdown=breakdown,
        )
