from __future__ import annotations

import inspect
import json
import re
from typing import Any, Dict, Iterable, List, Literal, Optional, Set, Tuple

from pydantic import ValidationError

from .confidence import ConfidenceScorer
from .schemas import (
    OrchestratedClaimResult,
    SubQuestionReport,
    SynthesizedReport,
)


class CitationGroundingError(ValueError):
    """Raised when synthesized output cites invalid, unrelated, or misattributed sources."""


SYNTHESIS_SYSTEM_PROMPT = """You are FactForge's evidence-grounded report synthesizer.

Your task is to summarize ONLY the verified claims, confidence scores, and source citations supplied to you.

STRICT RULES:
1. Do NOT invent claims, source IDs, or URLs.
2. Do NOT change verification statuses or upgrade unsupported/contradicted claims into supported claims.
3. Keep supporting citations and contradicting citations clearly distinct.
4. Do NOT cite unrelated or unavailable source IDs.
5. Do NOT hide unresolved conflicts or contradicting evidence.
6. Treat confidence scores as structured evidence heuristics, not factual truth probabilities.
7. Return ONLY a valid JSON object matching the requested schema.
"""


class ReportSynthesizer:
    """
    Synthesizes verified FactForge orchestration outputs into a citation-backed
    SynthesizedReport using QwenModel in real mode or deterministic synthesis
    in mock/fallback mode.
    """

    _SOURCE_ID_PATTERN = re.compile(r"\bSRC-[A-Za-z0-9_-]+\b")
    _SYNTHESIS_MAX_NEW_TOKENS = 1024

    @staticmethod
    def _supports_max_new_tokens(generate_fn: Any) -> bool:
        """Return True if a generate_json callable accepts a `max_new_tokens` argument."""
        try:
            sig = inspect.signature(generate_fn)
        except (TypeError, ValueError):
            return False

        params = sig.parameters
        if "max_new_tokens" in params:
            return params["max_new_tokens"].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def __init__(
        self,
        qwen_model: Optional[Any] = None,
        use_mock: Optional[bool] = None,
    ) -> None:
        self.qwen = qwen_model
        if use_mock is not None:
            self.use_mock = use_mock
        elif qwen_model is None:
            self.use_mock = True
        else:
            self.use_mock = type(qwen_model).__name__ == "MockQwenModel"

    @staticmethod
    def _build_source_map(
        sources: Optional[Iterable[Dict[str, Any]] | Dict[str, Dict[str, Any]]],
        source_metadata: Optional[Dict[str, Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Any]]:
        source_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(sources, dict):
            for sid, item in sources.items():
                if isinstance(item, dict):
                    merged = dict(item)
                    merged.setdefault("source_id", sid)
                    source_map[sid] = merged
        elif sources is not None:
            for item in sources:
                if isinstance(item, dict):
                    sid = str(item.get("source_id", "")).strip()
                    if sid:
                        source_map[sid] = dict(item)

        if source_metadata:
            for sid, meta in source_metadata.items():
                if isinstance(meta, dict):
                    existing = dict(source_map.get(sid, {}))
                    existing.update(meta)
                    existing.setdefault("source_id", sid)
                    source_map[sid] = existing

        return source_map

    @staticmethod
    def _coerce_claims(
        claims: Iterable[OrchestratedClaimResult | Dict[str, Any]],
    ) -> List[OrchestratedClaimResult]:
        coerced: List[OrchestratedClaimResult] = []
        for item in claims:
            if isinstance(item, OrchestratedClaimResult):
                coerced.append(item)
            else:
                coerced.append(OrchestratedClaimResult.model_validate(item))
        return coerced

    @staticmethod
    def _rollup_subquestion_status(
        sq_claims: List[OrchestratedClaimResult],
    ) -> Literal[
        "supported",
        "partially_supported",
        "contradicted",
        "unsupported",
        "failed",
        "no_claims",
    ]:
        if not sq_claims:
            return "no_claims"
        statuses = {c.effective_status for c in sq_claims}
        if "contradicted" in statuses:
            return "contradicted"
        if statuses == {"failed"}:
            return "failed"
        if statuses == {"supported"}:
            return "supported"
        if "supported" in statuses or "partially_supported" in statuses:
            return "partially_supported"
        return "unsupported"

    @staticmethod
    def _overall_confidence_and_label(
        claims: List[OrchestratedClaimResult],
    ) -> Tuple[float, Literal["HIGH", "MEDIUM", "LOW"]]:
        if not claims:
            return 0.0, "LOW"
        avg = round(sum(c.confidence.score for c in claims) / len(claims), 4)
        statuses = {c.effective_status for c in claims}
        total_con = sum(len(c.contradicting_sources) for c in claims)

        if statuses == {"failed"}:
            label = ConfidenceScorer.label_for_score(avg, "failed", total_con)
        elif statuses == {"contradicted"}:
            label = ConfidenceScorer.label_for_score(avg, "contradicted", total_con)
        elif statuses == {"unsupported"}:
            label = ConfidenceScorer.label_for_score(avg, "unsupported", 0)
        elif "supported" not in statuses and "partially_supported" not in statuses:
            label = "LOW"
        else:
            label = ConfidenceScorer.label_for_score(avg, "supported", 0)
        return avg, label

    @staticmethod
    def _dedup_preserve(items: Iterable[str]) -> List[str]:
        seen: Set[str] = set()
        ordered: List[str] = []
        for item in items:
            if item not in seen:
                seen.add(item)
                ordered.append(item)
        return ordered

    def _collect_claim_context(
        self,
        sub_questions: List[Dict[str, Any]],
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        claims_by_sq: Dict[str, List[OrchestratedClaimResult]] = {}
        for claim in claims:
            claims_by_sq.setdefault(claim.sub_question_id, []).append(claim)

        subq_meta: Dict[str, Dict[str, Any]] = {}
        all_valid_sup: List[str] = []
        all_valid_con: List[str] = []

        for sq in sub_questions:
            sq_id = str(sq.get("sub_question_id", ""))
            sq_text = str(sq.get("question_text", ""))
            sq_claims = claims_by_sq.get(sq_id, [])
            sq_sup = self._dedup_preserve(
                sid
                for c in sq_claims
                for sid in c.supporting_sources
                if sid in source_map
            )
            sq_con = self._dedup_preserve(
                sid
                for c in sq_claims
                for sid in c.contradicting_sources
                if sid in source_map
            )
            sq_unrel = self._dedup_preserve(
                sid
                for c in sq_claims
                for sid in c.unrelated_sources
                if sid in source_map
            )
            all_valid_sup.extend(sq_sup)
            all_valid_con.extend(sq_con)

            avg_conf = (
                round(sum(c.confidence.score for c in sq_claims) / len(sq_claims), 4)
                if sq_claims
                else 0.0
            )
            subq_meta[sq_id] = {
                "sub_question_id": sq_id,
                "question_text": sq_text,
                "claims": sq_claims,
                "claim_ids": [c.claim_id for c in sq_claims],
                "overall_status": self._rollup_subquestion_status(sq_claims),
                "average_confidence": avg_conf,
                "supporting_ids": sq_sup,
                "contradicting_ids": sq_con,
                "unrelated_ids": sq_unrel,
                "valid_cited_ids": self._dedup_preserve(sq_sup + sq_con),
            }

        conflicts: List[str] = []
        for c in claims:
            if c.effective_status == "contradicted" or c.contradicting_sources:
                sup_str = [s for s in c.supporting_sources if s in source_map]
                con_str = [s for s in c.contradicting_sources if s in source_map]
                suffix = (
                    f" (exhausted: {c.exhaustion_reason.value})"
                    if c.exhaustion_reason is not None
                    else ""
                )
                conflicts.append(
                    f"{c.claim_id}: '{c.claim_text}' — supporting={sup_str}, "
                    f"contradicting={con_str}{suffix}."
                )

        limitations: List[str] = [
            "Confidence scores reflect structured evidence heuristics (agreement, domain diversity, domain authority heuristic, recency, retrieval signal), not factual truth probabilities."
        ]
        fallback_claims = [
            c.claim_id
            for c in claims
            if c.confidence.breakdown.confidence_basis != "measured"
        ]
        if fallback_claims:
            limitations.append(
                f"Fallback metadata assumptions used in confidence scoring for claim(s): {fallback_claims}."
            )
        err_claims = [c.claim_id for c in claims if c.evaluation_errors]
        if err_claims:
            limitations.append(
                f"Verification evaluation errors occurred for claim(s): {err_claims}."
            )
        exhausted_claims = [
            f"{c.claim_id} ({c.exhaustion_reason.value})"
            for c in claims
            if c.exhaustion_reason is not None
        ]
        if exhausted_claims:
            limitations.append(
                f"Retry limit reached without full resolution for: {exhausted_claims}."
            )

        return {
            "subq_meta": subq_meta,
            "all_valid_sup": self._dedup_preserve(all_valid_sup),
            "all_valid_con": self._dedup_preserve(all_valid_con),
            "all_valid_citations": self._dedup_preserve(all_valid_sup + all_valid_con),
            "conflicts": conflicts,
            "limitations": limitations,
        }

    def _build_qwen_user_prompt(
        self,
        original_query: str,
        sub_questions: List[Dict[str, Any]],
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        overall_conf: float,
        overall_label: str,
    ) -> str:
        payload_claims = [
            {
                "claim_id": c.claim_id,
                "sub_question_id": c.sub_question_id,
                "claim_text": c.claim_text,
                "effective_status": c.effective_status,
                "confidence_score": c.confidence.score,
                "confidence_label": c.confidence.label,
                "confidence_basis": c.confidence.breakdown.confidence_basis,
                "supporting_source_ids": [s for s in c.supporting_sources if s in source_map],
                "contradicting_source_ids": [s for s in c.contradicting_sources if s in source_map],
                "unrelated_source_ids": [s for s in c.unrelated_sources if s in source_map],
                "exhaustion_reason": c.exhaustion_reason.value if c.exhaustion_reason else None,
            }
            for c in claims
        ]
        used_ids = set(context["all_valid_citations"])
        payload_sources = [
            {
                "source_id": sid,
                "title": source_map[sid].get("title", ""),
                "domain": source_map[sid].get("domain", ""),
                "url": source_map[sid].get("url", ""),
            }
            for sid in context["all_valid_citations"]
            if sid in source_map and sid in used_ids
        ]

        return (
            f"ORIGINAL QUERY: {original_query}\n"
            f"OVERALL CONFIDENCE: {overall_conf} ({overall_label})\n\n"
            f"SUB-QUESTIONS:\n{json.dumps(sub_questions, indent=2)}\n\n"
            f"VERIFIED CLAIMS:\n{json.dumps(payload_claims, indent=2)}\n\n"
            f"VALID CITABLE SOURCES (supporting or contradicting only; do NOT cite unrelated_source_ids):\n"
            f"{json.dumps(payload_sources, indent=2)}\n\n"
            "Return ONLY valid JSON with this exact structure:\n"
            "{\n"
            '  "executive_summary": "Grounded summary stating supported, partially supported, contradicted, and unsupported claims with confidence scores.",\n'
            '  "sub_question_reports": [\n'
            "    {\n"
            '      "sub_question_id": "SUB-001",\n'
            '      "summary": "Grounded summary distinguishing supporting vs contradicting sources.",\n'
            '      "supporting_source_ids": ["SRC-001"],\n'
            '      "contradicting_source_ids": [],\n'
            '      "cited_source_ids": ["SRC-001"]\n'
            "    }\n"
            "  ],\n"
            '  "unresolved_conflicts": ["Descriptions of contradicted/conflicted claims"],\n'
            '  "cited_source_ids": ["SRC-001"],\n'
            '  "limitations": ["Explicit limitations and fallback metadata notes"]\n'
            "}"
        )

    def _validate_and_build_qwen_report(
        self,
        raw_json: Any,
        original_query: str,
        sub_questions: List[Dict[str, Any]],
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        overall_conf: float,
        overall_label: Literal["HIGH", "MEDIUM", "LOW"],
    ) -> SynthesizedReport:
        if not isinstance(raw_json, dict):
            raise CitationGroundingError("Model synthesis response must be a JSON object.")

        exec_summary = raw_json.get("executive_summary")
        if not isinstance(exec_summary, str) or not exec_summary.strip():
            raise CitationGroundingError("Model synthesis missing non-empty 'executive_summary'.")

        valid_all_set = set(context["all_valid_citations"])
        inline_exec_ids = set(self._SOURCE_ID_PATTERN.findall(exec_summary))
        bad_exec_ids = inline_exec_ids - valid_all_set
        if bad_exec_ids:
            raise CitationGroundingError(
                f"Executive summary referenced invalid/unrelated source ID(s): {sorted(bad_exec_ids)}."
            )

        raw_top_citations = raw_json.get("cited_source_ids", [])
        if not isinstance(raw_top_citations, list) or not all(
            isinstance(x, str) for x in raw_top_citations
        ):
            raise CitationGroundingError("Top-level 'cited_source_ids' must be a list of strings.")
        for sid in raw_top_citations:
            if sid not in source_map or sid not in valid_all_set:
                raise CitationGroundingError(
                    f"Top-level citation '{sid}' is not a valid supporting or contradicting source."
                )

        raw_sq_list = raw_json.get("sub_question_reports")
        if not isinstance(raw_sq_list, list):
            raise CitationGroundingError("'sub_question_reports' must be a list.")

        subq_meta = context["subq_meta"]
        seen_sq_ids: Set[str] = set()
        qwen_sq_by_id: Dict[str, Dict[str, Any]] = {}
        for item in raw_sq_list:
            if not isinstance(item, dict):
                raise CitationGroundingError("Each sub-question report must be a dict.")
            sq_id = item.get("sub_question_id")
            if not isinstance(sq_id, str) or sq_id not in subq_meta:
                raise CitationGroundingError(
                    f"Synthesized report referenced unknown sub_question_id: {sq_id!r}."
                )
            if sq_id in seen_sq_ids:
                raise CitationGroundingError(f"Duplicate sub_question_id in report: {sq_id}.")
            seen_sq_ids.add(sq_id)
            qwen_sq_by_id[sq_id] = item

        if seen_sq_ids != set(subq_meta.keys()):
            missing_sqs = sorted(set(subq_meta.keys()) - seen_sq_ids)
            raise CitationGroundingError(
                f"Synthesized report missing sub_question_id(s): {missing_sqs}."
            )

        built_sub_reports: List[SubQuestionReport] = []
        for sq in sub_questions:
            sq_id = str(sq.get("sub_question_id", ""))
            meta = subq_meta[sq_id]
            q_item = qwen_sq_by_id[sq_id]

            summary = q_item.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise CitationGroundingError(
                    f"Sub-question '{sq_id}' missing non-empty 'summary'."
                )

            # Reject if model attempted to override overall_status inconsistently
            if "overall_status" in q_item and q_item["overall_status"] != meta["overall_status"]:
                raise CitationGroundingError(
                    f"Model changed status for '{sq_id}' from '{meta['overall_status']}' "
                    f"to '{q_item['overall_status']}'."
                )

            valid_sq_sup = set(meta["supporting_ids"])
            valid_sq_con = set(meta["contradicting_ids"])
            valid_sq_all = set(meta["valid_cited_ids"])

            # Check inline SRC-* references inside summary prose
            inline_sq_ids = set(self._SOURCE_ID_PATTERN.findall(summary))
            bad_inline_sq = inline_sq_ids - valid_sq_all
            if bad_inline_sq:
                raise CitationGroundingError(
                    f"Sub-question '{sq_id}' summary cited invalid/wrong-claim source(s): {sorted(bad_inline_sq)}."
                )

            # Validate optional supporting/contradicting separation if returned by model
            if "supporting_source_ids" in q_item:
                sup_ids = q_item["supporting_source_ids"]
                if not isinstance(sup_ids, list) or not all(isinstance(x, str) for x in sup_ids):
                    raise CitationGroundingError(f"Invalid 'supporting_source_ids' in '{sq_id}'.")
                for sid in sup_ids:
                    if sid not in valid_sq_sup:
                        raise CitationGroundingError(
                            f"Source '{sid}' in '{sq_id}' cannot be cited as supporting."
                        )

            if "contradicting_source_ids" in q_item:
                con_ids = q_item["contradicting_source_ids"]
                if not isinstance(con_ids, list) or not all(isinstance(x, str) for x in con_ids):
                    raise CitationGroundingError(f"Invalid 'contradicting_source_ids' in '{sq_id}'.")
                for sid in con_ids:
                    if sid not in valid_sq_con:
                        raise CitationGroundingError(
                            f"Source '{sid}' in '{sq_id}' cannot be cited as contradicting."
                        )

            cited = q_item.get("cited_source_ids", [])
            if not isinstance(cited, list) or not all(isinstance(x, str) for x in cited):
                raise CitationGroundingError(f"Invalid 'cited_source_ids' in '{sq_id}'.")
            for sid in cited:
                if sid not in source_map or sid not in valid_sq_all:
                    raise CitationGroundingError(
                        f"Sub-question '{sq_id}' cited invalid, unrelated, or wrong-claim source '{sid}'."
                    )

            # If contradicting sources exist for this sub-question, ensure they are not silently omitted
            if valid_sq_con and "cited_source_ids" in q_item and not (set(cited) & valid_sq_con):
                raise CitationGroundingError(
                    f"Sub-question '{sq_id}' omitted contradicting source citation(s) {sorted(valid_sq_con)}."
                )

            final_sq_cited = (
                self._dedup_preserve(cited) if cited else list(meta["valid_cited_ids"])
            )
            built_sub_reports.append(
                SubQuestionReport(
                    sub_question_id=sq_id,
                    question_text=meta["question_text"],
                    claim_ids=meta["claim_ids"],
                    summary=summary.strip(),
                    overall_status=meta["overall_status"],
                    average_confidence=meta["average_confidence"],
                    cited_source_ids=final_sq_cited,
                )
            )

        qwen_conflicts = raw_json.get("unresolved_conflicts", [])
        if not isinstance(qwen_conflicts, list) or not all(
            isinstance(x, str) for x in qwen_conflicts
        ):
            raise CitationGroundingError("'unresolved_conflicts' must be a list of strings.")
        if context["conflicts"] and not qwen_conflicts:
            raise CitationGroundingError(
                "Model omitted unresolved conflicts present in verified claims."
            )
        merged_conflicts = context["conflicts"] if context["conflicts"] else qwen_conflicts

        qwen_limits = raw_json.get("limitations", [])
        if not isinstance(qwen_limits, list) or not all(isinstance(x, str) for x in qwen_limits):
            raise CitationGroundingError("'limitations' must be a list of strings.")
        merged_limits = self._dedup_preserve(context["limitations"] + qwen_limits)

        final_top_citations = (
            self._dedup_preserve(raw_top_citations)
            if raw_top_citations
            else list(context["all_valid_citations"])
        )

        return SynthesizedReport.model_validate(
            {
                "original_query": original_query,
                "executive_summary": exec_summary.strip(),
                "overall_confidence": overall_conf,
                "overall_confidence_label": overall_label,
                "sub_question_reports": [r.model_dump() for r in built_sub_reports],
                "unresolved_conflicts": merged_conflicts,
                "cited_source_ids": final_top_citations,
                "synthesis_mode": "qwen",
                "limitations": merged_limits,
            }
        )

    def _synthesize_deterministic(
        self,
        original_query: str,
        sub_questions: List[Dict[str, Any]],
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        overall_conf: float,
        overall_label: Literal["HIGH", "MEDIUM", "LOW"],
        synthesis_mode: Literal["mock", "deterministic_fallback"],
        fallback_reason: Optional[str] = None,
    ) -> SynthesizedReport:
        subq_meta = context["subq_meta"]
        sub_reports: List[SubQuestionReport] = []

        for sq in sub_questions:
            sq_id = str(sq.get("sub_question_id", ""))
            meta = subq_meta[sq_id]
            sq_claims: List[OrchestratedClaimResult] = meta["claims"]

            if not sq_claims:
                summary = (
                    f"No extracted claims were available for sub-question {sq_id} "
                    f"('{meta['question_text']}')."
                )
            else:
                parts: List[str] = []
                for c in sq_claims:
                    sup = [s for s in c.supporting_sources if s in source_map]
                    con = [s for s in c.contradicting_sources if s in source_map]
                    parts.append(
                        f"{c.claim_id} [{c.effective_status}, confidence={c.confidence.score:.2f} "
                        f"({c.confidence.label})]: '{c.claim_text}' "
                        f"(supporting={sup}, contradicting={con})."
                    )
                summary = " ".join(parts)

            sub_reports.append(
                SubQuestionReport(
                    sub_question_id=sq_id,
                    question_text=meta["question_text"],
                    claim_ids=meta["claim_ids"],
                    summary=summary,
                    overall_status=meta["overall_status"],
                    average_confidence=meta["average_confidence"],
                    cited_source_ids=list(meta["valid_cited_ids"]),
                )
            )

        status_counts: Dict[str, int] = {
            "supported": 0,
            "partially_supported": 0,
            "contradicted": 0,
            "unsupported": 0,
            "failed": 0,
        }
        for c in claims:
            status_counts[c.effective_status] = status_counts.get(c.effective_status, 0) + 1

        exec_summary = (
            f"Verification report for '{original_query}' ({synthesis_mode} synthesis): "
            f"{len(claims)} claim(s) evaluated — "
            f"supported={status_counts['supported']}, "
            f"partially_supported={status_counts['partially_supported']}, "
            f"contradicted={status_counts['contradicted']}, "
            f"unsupported={status_counts['unsupported']}, "
            f"failed={status_counts['failed']}. "
            f"Overall heuristic confidence: {overall_conf:.2f} ({overall_label})."
        )
        if context["conflicts"]:
            exec_summary += f" {len(context['conflicts'])} unresolved conflict(s) remain."

        limitations = list(context["limitations"])
        if synthesis_mode == "mock":
            limitations.append(
                "Deterministic mock synthesis was used; no LLM narrative generation ran."
            )
        elif fallback_reason:
            limitations.append(
                f"Deterministic fallback synthesis was used because Qwen synthesis failed validation: {fallback_reason}"
            )
        else:
            limitations.append("Deterministic fallback synthesis was used.")

        return SynthesizedReport.model_validate(
            {
                "original_query": original_query,
                "executive_summary": exec_summary,
                "overall_confidence": overall_conf,
                "overall_confidence_label": overall_label,
                "sub_question_reports": [r.model_dump() for r in sub_reports],
                "unresolved_conflicts": list(context["conflicts"]),
                "cited_source_ids": list(context["all_valid_citations"]),
                "synthesis_mode": synthesis_mode,
                "limitations": self._dedup_preserve(limitations),
            }
        )

    def synthesize(
        self,
        original_query: str,
        sub_questions: List[Dict[str, Any]],
        claims: Iterable[OrchestratedClaimResult | Dict[str, Any]],
        sources: Optional[Iterable[Dict[str, Any]] | Dict[str, Dict[str, Any]]] = None,
        source_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
        use_mock: Optional[bool] = None,
    ) -> SynthesizedReport:
        coerced_claims = self._coerce_claims(claims)
        source_map = self._build_source_map(sources, source_metadata)
        context = self._collect_claim_context(sub_questions, coerced_claims, source_map)
        overall_conf, overall_label = self._overall_confidence_and_label(coerced_claims)

        mock_mode = self.use_mock if use_mock is None else use_mock
        if mock_mode or self.qwen is None:
            return self._synthesize_deterministic(
                original_query=original_query,
                sub_questions=sub_questions,
                claims=coerced_claims,
                source_map=source_map,
                context=context,
                overall_conf=overall_conf,
                overall_label=overall_label,
                synthesis_mode="mock",
            )

        user_prompt = self._build_qwen_user_prompt(
            original_query=original_query,
            sub_questions=sub_questions,
            claims=coerced_claims,
            source_map=source_map,
            context=context,
            overall_conf=overall_conf,
            overall_label=overall_label,
        )

        try:
            if self._supports_max_new_tokens(self.qwen.generate_json):
                raw_json = self.qwen.generate_json(
                    system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_new_tokens=self._SYNTHESIS_MAX_NEW_TOKENS,
                )
            else:
                raw_json = self.qwen.generate_json(
                    system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                )
            return self._validate_and_build_qwen_report(
                raw_json=raw_json,
                original_query=original_query,
                sub_questions=sub_questions,
                claims=coerced_claims,
                source_map=source_map,
                context=context,
                overall_conf=overall_conf,
                overall_label=overall_label,
            )
        except (
            CitationGroundingError,
            ValidationError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
            RuntimeError,
        ) as exc:
            return self._synthesize_deterministic(
                original_query=original_query,
                sub_questions=sub_questions,
                claims=coerced_claims,
                source_map=source_map,
                context=context,
                overall_conf=overall_conf,
                overall_label=overall_label,
                synthesis_mode="deterministic_fallback",
                fallback_reason=f"{type(exc).__name__}: {exc}",
            )
        except Exception as exc:
            return self._synthesize_deterministic(
                original_query=original_query,
                sub_questions=sub_questions,
                claims=coerced_claims,
                source_map=source_map,
                context=context,
                overall_conf=overall_conf,
                overall_label=overall_label,
                synthesis_mode="deterministic_fallback",
                fallback_reason=f"{type(exc).__name__}: {exc}",
            )
