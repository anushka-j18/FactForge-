from __future__ import annotations

import inspect
import json
import re
from typing import Any, Dict, Iterable, List, Literal, Optional, Set, Tuple

from pydantic import ValidationError

from src.data.text_normalization import extract_meaningful_tokens
from .confidence import ConfidenceScorer
from .schemas import (
    ClaimEvidenceEntry,
    ClaimLifecycleState,
    OrchestratedClaimResult,
    SourceCitationEntry,
    SubQuestionReport,
    SynthesizedReport,
    UnansweredQuestionEntry,
    UnresolvedClaimEntry,
    VerifiedFindingEntry,
)


class CitationGroundingError(ValueError):
    """Raised when synthesized output cites invalid, unrelated, or misattributed sources or IDs."""


SYNTHESIS_SYSTEM_PROMPT = """You are FactForge's evidence-grounded report synthesizer.

Your task is to summarize ONLY the verified claims, confidence scores, sub-questions, and source citations supplied to you.

STRICT RULES:
1. Closed-world IDs ONLY: Do NOT invent claim IDs (CLM-*), source IDs (SRC-*), sub-question IDs (SUB-*), or URLs. Every ID you mention must come verbatim from the supplied allowed lists.
2. Include EVERY supplied sub_question_id as a key in `sub_question_summaries` exactly once and NEVER add extra sub-question IDs.
3. For any sub-question whose `overall_status` is `no_claims`, note ONLY inside `sub_question_summaries[sub_question_id]` that it remained unanswered because zero claims were retrieved for that sub-question — NEVER state in `executive_summary` that zero or no verified claims exist overall when any claims are present, and NEVER describe an unanswered `no_claims` sub-question as officially announced, confirmed, or verified.
4. Do NOT change verification statuses or upgrade unsupported, contradicted, or failed claims into supported claims, and NEVER convert extracted `unsupported` claims into stated facts. When `supported == 0` and `partially_supported == 0` with `unsupported > 0`, explicitly state in both `executive_summary` and the sub-question summary that the claims remain unsupported/unverified.
5. Only mention contradictions or conflicting sources when contradicted > 0.
6. Do NOT cite unrelated or unavailable source IDs.
7. Do NOT hide unresolved claims, unresolved conflicts, evaluation errors, or evidence limitations. Only describe verdict categories (supported, partially_supported, contradicted, unsupported, failed) with count > 0. When partially_supported > 0, `executive_summary` MUST explicitly acknowledge the partially supported finding(s). Mixed outcomes must explicitly distinguish supported/partially supported findings from unsupported claims and unanswered sub-questions.
8. For `direct_answer`: answer the user's original question in clear, natural language using ONLY `supported` and `partially_supported` claims with inline source citations (`[SRC-...]`), clearly noting any unanswered or unsupported parts. Never narrate `unsupported`, `contradicted`, or `failed` claims as established facts, never invent missing facts, and if `supported == 0` and `partially_supported == 0` (or 0 usable claims exist), explicitly state that a reliable answer could not be established.
9. Return ONLY a valid JSON object matching the requested narrative schema (supporting citations, verified findings, unanswered breakdowns, conflicts, and limitations will be assembled deterministically).
"""


class ReportSynthesizer:
    """
    Synthesizes verified FactForge orchestration outputs into a citation-backed
    SynthesizedReport using QwenModel in real mode or deterministic synthesis
    in mock/fallback mode.
    """

    _SOURCE_ID_PATTERN = re.compile(r"\bSRC-[A-Za-z0-9_-]+\b")
    _CLAIM_ID_PATTERN = re.compile(r"\bCLM-[A-Za-z0-9_-]+\b")
    _SUBQ_ID_PATTERN = re.compile(r"\bSUB-[A-Za-z0-9_-]+\b")
    _SYNTHESIS_MAX_NEW_TOKENS = 1024
    _CONTRADICTION_TERM_RE = re.compile(
        r"\b(contradict(?:ed|ing|ory|ion|ions)?|conflict(?:s|ing|ed)?|disagree(?:s|d|ment)?)\b",
        flags=re.IGNORECASE,
    )
    _CONFLICT_EXISTENCE_NEG_RE = re.compile(
        r"\b(?:no|zero|0|without|not|neither)\s+(?:any\s+|unresolved\s+|detected\s+)?"
        r"(?:contradict(?:ed|ing|ory|ion|ions)?|conflict(?:s|ing|ed)?|disagree(?:s|d|ment)?)\b",
        flags=re.IGNORECASE,
    )
    _BLANKET_ALL_SUPPORTED_RE = re.compile(
        r"\b(?:all|every)\s+claims?\s+(?:are|were|is\s+)?(?:fully\s+)?supported\b"
        r"|\ball\s+claims?\s+resolved\s+cleanly\b"
        r"|\bno\s+(?:source\s+)?evaluation\s+errors\b"
        r"|\b100%\s+supported\b",
        flags=re.IGNORECASE,
    )
    _NO_CLAIMS_ASSERTION_RE = re.compile(
        r"\b(?:"
        r"no\s+(?:verified\s+|extracted\s+)?claims?\s+(?:are\s+|were\s+|remain\s+)?(?:available|found|extracted|verified|present|exist)"
        r"|zero\s+(?:verified\s+|extracted\s+)?claims?"
        r"|0\s+(?:verified\s+|extracted\s+)?claims?"
        r"|no\s+claims?\s+at\s+all"
        r")\b",
        flags=re.IGNORECASE,
    )
    _NO_SUPPORT_ASSERTION_RE = re.compile(
        r"\b(?:"
        r"no\s+(?:supported|supporting)\s+(?:claims?|findings?|evidence)"
        r"|zero\s+(?:supported|supporting)\s+(?:claims?|findings?)"
        r"|none\s+of\s+the\s+claims?\s+(?:are|were)\s+(?:partially\s+)?supported"
        r"|(?:all|every)\s+claims?\s+(?:are|were|remain)\s+unsupported"
        r")\b",
        flags=re.IGNORECASE,
    )
    _PARTIAL_SUPPORT_ACK_RE = re.compile(
        r"\b(?:partially[\s-]+supported|partially_supported|partial\s+support|single[\s-]+source\s+support)\b",
        flags=re.IGNORECASE,
    )
    _UNSUPPORTED_ACK_RE = re.compile(
        r"\b(?:"
        r"unsupported"
        r"|unverified"
        r"|uncorroborated"
        r"|not\s+(?:independently\s+)?(?:verified|supported|confirmed|corroborated|established)"
        r"|could\s+not\s+be\s+(?:verified|confirmed|supported)"
        r"|remain(?:s|ed)?\s+(?:unresolved|unverified|unsupported|uncorroborated)"
        r"|lack(?:s|ed|ing)?\s+(?:corroborating|supporting)\s+(?:evidence|sources?)"
        r")\b",
        flags=re.IGNORECASE,
    )
    _NO_CLAIMS_ACK_RE = re.compile(
        r"\b(?:"
        r"unanswered"
        r"|no\s+(?:verified\s+|extracted\s+)?claims"
        r"|zero\s+(?:verified\s+|extracted\s+)?claims"
        r"|no\s+(?:usable\s+)?sources"
        r"|not\s+answered"
        r"|remain(?:s|ed)?\s+unverified"
        r")\b",
        flags=re.IGNORECASE,
    )
    _UNVERIFIED_CONFIRMATION_RE = re.compile(
        r"\b(?:"
        r"officially\s+(?:announced|released|confirmed|verified|supported)"
        r"|(?:was|is|are|were|has\s+been|have\s+been)\s+(?:officially\s+)?(?:announced|confirmed|verified|established|supported|proven)"
        r")\b",
        flags=re.IGNORECASE,
    )
    _ASSERTIVE_FACT_VERB_RE = re.compile(
        r"\b(?:is|are|was|were|introduces|introduced|adds|added|includes|included|supports|supported|provides|provided|announced|released)\b",
        flags=re.IGNORECASE,
    )
    _UNVERIFIED_OR_CONFLICT_ACK_RE = re.compile(
        _UNSUPPORTED_ACK_RE.pattern
        + r"|\b(?:contradict(?:ed|ing|ory|ion|ions)?|conflict(?:s|ing|ed)?|disagree(?:s|d|ment)?|failed\s+verification)\b",
        flags=re.IGNORECASE,
    )
    _DIRECT_ANSWER_UNVERIFIED_ACK_RE = re.compile(
        r"\b(?:"
        r"unsupported"
        r"|unverified"
        r"|uncorroborated"
        r"|insufficient\s+(?:corroborating\s+|supporting\s+)?evidence"
        r"|could\s+not\s+be\s+(?:established|verified|confirmed|supported|answered)"
        r"|cannot\s+be\s+(?:established|verified|confirmed|supported|answered)"
        r"|no\s+reliable\s+answer"
        r"|no\s+(?:usable\s+|verified\s+|supporting\s+)?(?:evidence|claims|findings)"
        r"|not\s+(?:independently\s+)?(?:verified|supported|confirmed|established)"
        r"|unanswered"
        r"|contradict(?:ed|ing|ory|ion|ions)?"
        r"|failed"
        r")\b",
        flags=re.IGNORECASE,
    )
    _SYNTH_GENERIC_TOKENS = frozenset({"claim", "claims", "fact", "facts", "evidence", "source", "sources"})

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
        resolution_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        claims_by_sq: Dict[str, List[OrchestratedClaimResult]] = {}
        for claim in claims:
            claims_by_sq.setdefault(claim.sub_question_id, []).append(claim)

        subq_meta: Dict[str, Dict[str, Any]] = {}
        subq_order: List[str] = []
        all_valid_sup: List[str] = []
        all_valid_con: List[str] = []

        def _register_subq(sq_id: str, sq_text: str) -> None:
            if not sq_id or sq_id in subq_meta:
                return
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
            subq_order.append(sq_id)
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

        for sq in sub_questions:
            if not isinstance(sq, dict):
                continue
            sq_id = str(sq.get("sub_question_id", "")).strip()
            sq_text = str(sq.get("question_text", ""))
            _register_subq(sq_id, sq_text)

        # Defensively preserve any standalone claims whose sub_question_id was omitted from sub_questions
        for sq_id in claims_by_sq:
            if sq_id not in subq_meta:
                _register_subq(sq_id, f"(Sub-question metadata unavailable for {sq_id})")

        status_counts: Dict[str, int] = {
            "supported": 0,
            "partially_supported": 0,
            "contradicted": 0,
            "unsupported": 0,
            "failed": 0,
        }
        for c in claims:
            status_counts[c.effective_status] = status_counts.get(c.effective_status, 0) + 1

        unanswered_sq_ids = [
            sq_id for sq_id in subq_order if subq_meta[sq_id]["overall_status"] == "no_claims"
        ]
        claims_with_eval_errors = sum(1 for c in claims if len(c.evaluation_errors) > 0)
        total_eval_errors = sum(len(c.evaluation_errors) for c in claims)
        retry_exhausted_count = sum(
            1
            for c in claims
            if c.final_state == ClaimLifecycleState.RETRY_EXHAUSTED
            or c.exhaustion_reason is not None
        )

        if resolution_summary is not None:
            resolved_claims_with_errors = int(
                resolution_summary.get("claims_with_evaluation_errors", claims_with_eval_errors)
            )
            resolved_total_errors = int(
                resolution_summary.get("total_evaluation_errors", total_eval_errors)
            )
            resolved_unanswered_count = int(
                resolution_summary.get("unanswered_sub_questions", len(unanswered_sq_ids))
            )
            resolved_all_claims = bool(resolution_summary.get("all_claims_resolved", False))
            resolved_status = str(
                resolution_summary.get("resolution_status", "completed_with_unresolved")
            )
            resolved_verification_succeeded = bool(
                resolution_summary.get("verification_succeeded", resolved_all_claims)
            )
        else:
            has_claims = len(claims) > 0
            resolved_claims_with_errors = claims_with_eval_errors
            resolved_total_errors = total_eval_errors
            resolved_unanswered_count = len(unanswered_sq_ids)
            resolved_all_claims = (
                has_claims
                and retry_exhausted_count == 0
                and resolved_claims_with_errors == 0
                and resolved_unanswered_count == 0
                and all(
                    c.effective_status in ("supported", "partially_supported")
                    for c in claims
                )
            )
            if not has_claims:
                resolved_status = "incomplete"
            elif resolved_all_claims:
                resolved_status = "resolved"
            else:
                resolved_status = "completed_with_unresolved"
            resolved_verification_succeeded = resolved_all_claims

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
        if not claims:
            limitations.append("No verified claims were available for synthesis.")
        if unanswered_sq_ids:
            limitations.append(
                f"Sub-question(s) without verified claims remain unanswered: {unanswered_sq_ids}."
            )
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
                f"Verification evaluation errors occurred for claim(s): {err_claims} ({total_eval_errors} total evaluation error(s))."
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
            "subq_order": subq_order,
            "subq_meta": subq_meta,
            "valid_claim_ids": self._dedup_preserve(c.claim_id for c in claims),
            "all_valid_sup": self._dedup_preserve(all_valid_sup),
            "all_valid_con": self._dedup_preserve(all_valid_con),
            "all_valid_citations": self._dedup_preserve(all_valid_sup + all_valid_con),
            "status_counts": status_counts,
            "unanswered_sq_ids": unanswered_sq_ids,
            "claims_with_eval_errors": resolved_claims_with_errors,
            "total_eval_errors": resolved_total_errors,
            "retry_exhausted_count": retry_exhausted_count,
            "unanswered_sub_questions_count": resolved_unanswered_count,
            "all_claims_resolved": resolved_all_claims,
            "resolution_status": resolved_status,
            "verification_succeeded": resolved_verification_succeeded,
            "conflicts": conflicts,
            "limitations": limitations,
        }

    def _build_qwen_user_prompt(
        self,
        original_query: str,
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        overall_conf: float,
        overall_label: str,
    ) -> str:
        allowed_subq_ids = list(context["subq_order"])
        allowed_claim_ids = list(context["valid_claim_ids"])
        allowed_source_ids = list(context["all_valid_citations"])

        payload_sub_questions = [
            {
                "sub_question_id": sq_id,
                "question_text": context["subq_meta"][sq_id]["question_text"],
                "overall_status": context["subq_meta"][sq_id]["overall_status"],
                "claim_ids": context["subq_meta"][sq_id]["claim_ids"],
                "supporting_source_ids": context["subq_meta"][sq_id]["supporting_ids"],
                "contradicting_source_ids": context["subq_meta"][sq_id]["contradicting_ids"],
            }
            for sq_id in allowed_subq_ids
        ]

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
                "evaluation_error_count": len(c.evaluation_errors),
            }
            for c in claims
        ]
        payload_sources = [
            {
                "source_id": sid,
                "title": source_map[sid].get("title", ""),
                "domain": source_map[sid].get("domain", ""),
                "url": source_map[sid].get("url", ""),
            }
            for sid in allowed_source_ids
            if sid in source_map
        ]

        example_sq_id = allowed_subq_ids[0] if allowed_subq_ids else "SUB-001"
        example_src_id = allowed_source_ids[0] if allowed_source_ids else "SRC-001"
        outcome_summary = {
            "resolution_status": context["resolution_status"],
            "verification_succeeded": context["verification_succeeded"],
            "status_counts": context["status_counts"],
            "unanswered_sub_question_ids": context["unanswered_sq_ids"],
            "claims_with_evaluation_errors": context["claims_with_eval_errors"],
            "total_evaluation_errors": context["total_eval_errors"],
            "retry_exhausted": context["retry_exhausted_count"],
        }

        has_conflicts = context["status_counts"].get("contradicted", 0) > 0 or bool(context["conflicts"])
        has_unanswered = bool(context["unanswered_sq_ids"])
        answered_sq_ids = [
            sq_id for sq_id in allowed_subq_ids if sq_id not in set(context["unanswered_sq_ids"])
        ]
        claim_count = len(claims)
        sup_count = int(context["status_counts"].get("supported", 0))
        part_count = int(context["status_counts"].get("partially_supported", 0))
        con_count = int(context["status_counts"].get("contradicted", 0))
        unsup_count = int(context["status_counts"].get("unsupported", 0))

        if claim_count > 0:
            claims_presence_rule = (
                f"IMPORTANT: {claim_count} verified claim(s) ARE present in VERIFIED CLAIMS above "
                f"(supported={sup_count}, partially_supported={part_count}, "
                f"contradicted={con_count}, unsupported={unsup_count}). "
                "Do NOT state in executive_summary that no verified claims exist or are available.\n"
            )
            if sup_count == 0 and part_count == 0 and unsup_count > 0:
                claims_presence_rule += (
                    f"ALL-UNSUPPORTED TEMPLATE: supported=0 and partially_supported=0 — ALL {unsup_count} evaluated claim(s) remain UNSUPPORTED. "
                    "NEVER narrate extracted unsupported claims as established facts. "
                    f"Use this pattern in executive_summary: 'All {unsup_count} evaluated claim(s) remain unsupported/unverified after verification "
                    "(confidence LOW), so the assertions could not be established from independent evidence.'\n"
                )
            elif (sup_count + part_count) > 0 and unsup_count > 0:
                unsupported_ids = [
                    c.claim_id for c in claims if c.effective_status == "unsupported"
                ]
                claims_presence_rule += (
                    f"MIXED-OUTCOME TEMPLATE: Separate verified findings from unsupported claim(s) {unsupported_ids}. "
                    "State what is supported or partially supported first, then explicitly label unsupported claim(s) as 'unsupported' — "
                    "NEVER present unsupported claim(s) as established fact.\n"
                )
            if part_count > 0:
                claims_presence_rule += (
                    f"PARTIAL SUPPORT REQUIREMENT: {part_count} claim(s) are partially_supported — "
                    "executive_summary MUST explicitly include the phrase 'partially supported' "
                    f"(for example: '{part_count} claim(s) are partially supported ...') "
                    "and summarize their verified finding cleanly.\n"
                )
        else:
            claims_presence_rule = ""

        if has_unanswered and claim_count > 0:
            no_claims_rule = (
                f"UNANSWERED SUB-QUESTION GUIDANCE: Only {context['unanswered_sq_ids']} remained unanswered; "
                f"report that solely inside sub_question_summaries for {context['unanswered_sq_ids']} "
                "(NEVER say they are 'officially announced', 'confirmed', or 'verified'), while "
                f"executive_summary reports BOTH the verified/unsupported claim outcome of {answered_sq_ids} "
                f"and explicitly states that {context['unanswered_sq_ids']} remained unanswered.\n"
            )
        elif has_unanswered:
            no_claims_rule = (
                "Since 0 claims exist across all sub-questions, state clearly that all sub-questions remained unanswered.\n"
            )
        else:
            no_claims_rule = ""

        conflict_rule = (
            "Mention the unresolved contradiction(s) accurately.\n"
            if has_conflicts
            else "Since contradicted == 0, do NOT mention contradictions or conflicting sources.\n"
        )
        narrative_subq_schema = {}
        for sq_id in allowed_subq_ids:
            sq_status = context["subq_meta"][sq_id]["overall_status"]
            if sq_status == "no_claims":
                narrative_subq_schema[sq_id] = (
                    f"{sq_id} remained unanswered (zero claims retrieved; never assert confirmation)."
                )
            elif sq_status == "unsupported":
                narrative_subq_schema[sq_id] = (
                    f"Claims for {sq_id} remain unsupported/unverified (do not state as facts)."
                )
            elif sq_status == "contradicted":
                narrative_subq_schema[sq_id] = (
                    f"Sources conflict on {sq_id} (cite supporting and contradicting SRC-* IDs)."
                )
            else:
                narrative_subq_schema[sq_id] = (
                    f"1-sentence grounded summary for {sq_id} citing valid SRC-* IDs."
                )

        if sup_count == 0 and part_count == 0:
            direct_answer_hint = (
                "State that a reliable answer could not be established from available evidence "
                "(no unsupported claims as facts)."
            )
            exec_schema_hint = (
                f"2-3 sentences: state all {unsup_count} claim(s) remain unsupported/unverified, "
                "plus unanswered sub-questions and limitations."
                if unsup_count > 0
                else "2-3 sentences: state no verified claims were established plus unanswered sub-questions and limitations."
            )
        elif part_count > 0 or unsup_count > 0 or con_count > 0 or has_unanswered:
            direct_answer_hint = (
                "Natural-language partial answer from supported/partially_supported claims with [SRC-*] citations; "
                "note unanswered/unsupported parts without stating unsupported claims as facts."
            )
            if part_count > 0:
                exec_schema_hint = (
                    f"2-3 sentences explicitly using the words 'partially supported' for the {part_count} partial finding(s), "
                    "plus unsupported/unanswered counts and confidence."
                )
            else:
                exec_schema_hint = (
                    "2-3 sentences separating supported findings from unsupported/unanswered counts and confidence."
                )
        else:
            direct_answer_hint = (
                "Clear natural-language answer grounded in verified supported claims with [SRC-*] citations."
            )
            exec_schema_hint = (
                "2-3 sentences summarizing verified findings, non-zero verdict counts, heuristic confidence, and limitations."
            )
        schema_example = json.dumps(
            {
                "direct_answer": direct_answer_hint,
                "executive_summary": exec_schema_hint,
                "sub_question_summaries": narrative_subq_schema,
            },
            indent=2,
        )

        return (
            f"ORIGINAL QUERY: {original_query}\n"
            f"OVERALL CONFIDENCE: {overall_conf} ({overall_label})\n"
            f"OVERALL VERIFICATION OUTCOME: {json.dumps(outcome_summary)}\n\n"
            f"ALLOWED sub_question_id VALUES (include EVERY ID below once as a key in sub_question_summaries; never invent extras): "
            f"{json.dumps(allowed_subq_ids)}\n"
            f"ALLOWED claim_id VALUES (never invent claim IDs): {json.dumps(allowed_claim_ids)}\n"
            f"ALLOWED citable source_id VALUES (supporting/contradicting only; never cite unrelated sources or invent IDs): "
            f"{json.dumps(allowed_source_ids)}\n\n"
            f"SUB-QUESTIONS:\n{json.dumps(payload_sub_questions, indent=2)}\n\n"
            f"VERIFIED CLAIMS:\n{json.dumps(payload_claims, indent=2)}\n\n"
            f"VALID CITABLE SOURCES:\n{json.dumps(payload_sources, indent=2)}\n\n"
            f"{claims_presence_rule}"
            f"{no_claims_rule}"
            f"{conflict_rule}"
            f"REQUIRED KEYS IN sub_question_summaries: {json.dumps(allowed_subq_ids)}\n"
            "Return ONLY a valid JSON object matching this compact schema "
            "(citations, verified findings, conflicts, and limitations are assembled deterministically):\n"
            f"{schema_example}"
        )

    @classmethod
    def _has_affirmative_contradiction_mention(cls, text: str) -> bool:
        """Return True if text asserts contradictions/conflicts without negating them."""
        for match in cls._CONTRADICTION_TERM_RE.finditer(text or ""):
            start = max(0, match.start() - 40)
            prefix = (text or "")[start:match.start()]
            # Split at sentence/clause boundaries so a negation earlier in the sentence doesn't mask a later clause
            clause_prefix = re.split(r"[.;,!?\n]", prefix)[-1]
            suffix = (text or "")[match.end():match.end() + 8]
            if re.match(r"\s*[:=]\s*(?:0\b|\[\])", suffix):
                continue
            if re.search(r"\b(?:no|zero|0|without|not|neither)\b", clause_prefix, flags=re.IGNORECASE):
                continue
            return True
        return False

    @staticmethod
    def _has_unnegated_term(text: str, pattern: str) -> bool:
        for match in re.finditer(pattern, text or "", flags=re.IGNORECASE):
            start = max(0, match.start() - 32)
            clause_prefix = re.split(r"[.;,!?\n]", (text or "")[start:match.start()])[-1]
            suffix = (text or "")[match.end():match.end() + 8]
            if re.match(r"\s*[:=]\s*(?:0\b|\[\])", suffix):
                continue
            if re.search(r"\b(?:no|zero|0|without|not|neither|none)\b", clause_prefix, flags=re.IGNORECASE):
                continue
            return True
        return False

    @classmethod
    def _find_unqualified_unsupported_sentence(
        cls,
        text: str,
        context: Dict[str, Any],
        statuses: Tuple[str, ...] = ("unsupported",),
    ) -> Optional[str]:
        """
        Return the ID of an unverified claim (matching `statuses`) if a sentence in `text`
        narrates it as an established fact without qualifying it as unverified/conflicted and
        without backing by an independently supported or partially_supported claim.
        """
        target_claims: List[OrchestratedClaimResult] = []
        verified_claims: List[OrchestratedClaimResult] = []
        verified_tokens: Set[str] = set()
        target_status_set = set(statuses)

        for meta in context["subq_meta"].values():
            for claim in meta.get("claims", []):
                if claim.effective_status in target_status_set:
                    target_claims.append(claim)
                elif claim.effective_status in ("supported", "partially_supported"):
                    verified_claims.append(claim)
                    verified_tokens |= (
                        extract_meaningful_tokens(claim.claim_text) - cls._SYNTH_GENERIC_TOKENS
                    )

        if not target_claims:
            return None

        verified_claim_token_sets = [
            extract_meaningful_tokens(vc.claim_text) - cls._SYNTH_GENERIC_TOKENS
            for vc in verified_claims
        ]
        sentences = [
            s.strip()
            for s in re.split(
                r"(?<=[.!?;])\s+|\n+|,\s+(?:while|whereas|but|however)\s+|\s+(?:while|whereas)\s+",
                (text or "").strip(),
                flags=re.IGNORECASE,
            )
            if s.strip()
        ]
        ack_pattern = (
            cls._UNSUPPORTED_ACK_RE
            if target_status_set == {"unsupported"}
            else cls._UNVERIFIED_OR_CONFLICT_ACK_RE
        )
        for sent in sentences:
            if ack_pattern.search(sent):
                continue
            if not cls._ASSERTIVE_FACT_VERB_RE.search(sent):
                continue
            sent_tokens = extract_meaningful_tokens(sent) - cls._SYNTH_GENERIC_TOKENS
            for uc in target_claims:
                if uc.claim_id in sent:
                    return uc.claim_id
                u_tokens = extract_meaningful_tokens(uc.claim_text) - cls._SYNTH_GENERIC_TOKENS
                if not u_tokens:
                    continue
                overlap_all = sent_tokens & u_tokens
                u_unique = u_tokens - verified_tokens
                overlap_unique = sent_tokens & u_unique
                min_overlap = min(3, len(u_tokens))
                if len(overlap_all) < min_overlap:
                    continue
                has_unique_trigger = (
                    len(overlap_unique) >= min(2, len(u_unique))
                    if u_unique
                    else (not verified_tokens and len(overlap_all) >= 2)
                )
                if not has_unique_trigger:
                    continue
                max_verified_overlap = max(
                    (len(sent_tokens & vt) for vt in verified_claim_token_sets),
                    default=0,
                )
                if max_verified_overlap <= len(overlap_all):
                    return uc.claim_id
        return None

    @classmethod
    def _find_unverified_no_claims_confirmation(
        cls, exec_summary: str, context: Dict[str, Any]
    ) -> Optional[str]:
        """
        Return the sub_question_id of an unanswered ('no_claims') sub-question if executive_summary
        asserts unverified confirmation or official announcement for that sub-question.
        """
        unanswered_ids = list(context.get("unanswered_sq_ids", []))
        if not unanswered_ids:
            return None

        verified_tokens: Set[str] = set()
        for meta in context["subq_meta"].values():
            for claim in meta.get("claims", []):
                if claim.effective_status in ("supported", "partially_supported"):
                    verified_tokens |= (
                        extract_meaningful_tokens(claim.claim_text) - cls._SYNTH_GENERIC_TOKENS
                    )

        sentences = [
            s.strip()
            for s in re.split(
                r"(?<=[.!?;])\s+|\n+|,\s+(?:while|whereas|but|however)\s+|\s+(?:while|whereas)\s+",
                (exec_summary or "").strip(),
                flags=re.IGNORECASE,
            )
            if s.strip()
        ]
        for sq_id in unanswered_ids:
            sq_meta = context["subq_meta"][sq_id]
            q_tokens = extract_meaningful_tokens(sq_meta["question_text"]) - cls._SYNTH_GENERIC_TOKENS
            q_facet = q_tokens - verified_tokens
            if not q_facet:
                q_facet = q_tokens
            for sent in sentences:
                sent_tokens = extract_meaningful_tokens(sent) - cls._SYNTH_GENERIC_TOKENS
                targets_unanswered = sq_id in sent or (
                    bool(q_facet) and len(sent_tokens & q_facet) >= min(2, len(q_facet))
                )
                if not targets_unanswered:
                    continue
                if cls._has_unnegated_term(sent, cls._UNVERIFIED_CONFIRMATION_RE.pattern):
                    return sq_id
        return None

    def _validate_semantic_consistency(
        self,
        *,
        exec_summary: str,
        built_sub_reports: List[SubQuestionReport],
        qwen_conflicts: List[str],
        qwen_limits: List[str],
        context: Dict[str, Any],
        direct_answer: Optional[str] = None,
    ) -> None:
        """Reject Qwen synthesis outputs that semantically contradict actual verified outcomes."""
        status_counts: Dict[str, int] = context["status_counts"]
        supported_count = int(status_counts.get("supported", 0))
        contradicted_count = int(status_counts.get("contradicted", 0))
        partially_supported_count = int(status_counts.get("partially_supported", 0))
        unsupported_count = int(status_counts.get("unsupported", 0))
        failed_count = int(status_counts.get("failed", 0))
        has_conflicts = contradicted_count > 0 or bool(context["conflicts"])

        if not has_conflicts:
            if qwen_conflicts:
                raise CitationGroundingError(
                    "Model synthesis reported non-empty 'unresolved_conflicts' when contradicted_claims_count is 0."
                )
            if self._has_affirmative_contradiction_mention(exec_summary):
                raise CitationGroundingError(
                    "Model executive_summary reported contradictions/conflicts despite 0 contradicted claims."
                )
            for idx, lim in enumerate(qwen_limits):
                if self._has_affirmative_contradiction_mention(lim):
                    raise CitationGroundingError(
                        f"Model limitation entry [{idx}] reported contradictions/conflicts despite 0 contradicted claims."
                    )
        else:
            if self._CONFLICT_EXISTENCE_NEG_RE.search(exec_summary):
                raise CitationGroundingError(
                    "Model executive_summary denied contradictions despite contradicted claims existing."
                )

        for r in built_sub_reports:
            meta = context["subq_meta"][r.sub_question_id]
            sq_has_con = bool(meta["contradicting_ids"]) or meta["overall_status"] == "contradicted"
            if not sq_has_con and self._has_affirmative_contradiction_mention(r.summary):
                raise CitationGroundingError(
                    f"Sub-question '{r.sub_question_id}' summary reported contradictions despite 0 contradicting sources."
                )
            if meta["overall_status"] in ("unsupported", "failed"):
                if self._BLANKET_ALL_SUPPORTED_RE.search(r.summary):
                    raise CitationGroundingError(
                        f"Sub-question '{r.sub_question_id}' summary falsely claimed support despite '{meta['overall_status']}' status."
                    )
                if meta["overall_status"] == "unsupported":
                    if self._has_unnegated_term(r.summary, self._UNVERIFIED_CONFIRMATION_RE.pattern):
                        raise CitationGroundingError(
                            f"Sub-question '{r.sub_question_id}' summary claimed confirmation/support despite 'unsupported' status."
                        )
                    if not self._UNSUPPORTED_ACK_RE.search(r.summary):
                        raise CitationGroundingError(
                            f"Sub-question '{r.sub_question_id}' summary failed to acknowledge its unsupported/unverified status."
                        )
            elif meta["overall_status"] == "no_claims":
                if self._has_unnegated_term(r.summary, self._UNVERIFIED_CONFIRMATION_RE.pattern):
                    raise CitationGroundingError(
                        f"Sub-question '{r.sub_question_id}' summary falsely claimed confirmation/announcement despite 'no_claims' status."
                    )
                if not self._NO_CLAIMS_ACK_RE.search(r.summary):
                    raise CitationGroundingError(
                        f"Sub-question '{r.sub_question_id}' summary failed to indicate it remained unanswered/unverified despite 'no_claims' status."
                    )

        if partially_supported_count == 0 and self._has_unnegated_term(exec_summary, r"\bpartially\s+supported\b"):
            raise CitationGroundingError(
                "Model executive_summary mentioned partially supported claims despite count=0."
            )
        if unsupported_count == 0 and self._has_unnegated_term(exec_summary, r"\bunsupported\b"):
            raise CitationGroundingError(
                "Model executive_summary mentioned unsupported claims despite count=0."
            )
        if failed_count == 0 and self._has_unnegated_term(exec_summary, r"\b(?:failed\s+claims?|claims?\s+failed)\b"):
            raise CitationGroundingError(
                "Model executive_summary mentioned failed claims despite count=0."
            )

        if not context["all_claims_resolved"] and self._BLANKET_ALL_SUPPORTED_RE.search(exec_summary):
            raise CitationGroundingError(
                "Model executive_summary overstated complete resolution despite unresolved items or evaluation errors."
            )

        if len(context["valid_claim_ids"]) > 0:
            if self._NO_CLAIMS_ASSERTION_RE.search(exec_summary):
                raise CitationGroundingError(
                    "Model executive_summary falsely claimed no verified claims exist when valid claims are present."
                )
            if (supported_count + partially_supported_count) > 0 and self._NO_SUPPORT_ASSERTION_RE.search(
                exec_summary
            ):
                raise CitationGroundingError(
                    "Model executive_summary denied support despite supported or partially_supported claims existing."
                )
            if partially_supported_count > 0 and not self._PARTIAL_SUPPORT_ACK_RE.search(exec_summary):
                raise CitationGroundingError(
                    "Model executive_summary failed to acknowledge partially supported claims present in verified outcomes."
                )

            # Claim-aware & sub-question-aware validation for unsupported / all-unsupported / no_claims safety
            if unsupported_count > 0:
                if (supported_count + partially_supported_count) == 0:
                    if not self._UNSUPPORTED_ACK_RE.search(exec_summary):
                        raise CitationGroundingError(
                            "Model executive_summary failed to acknowledge that all evaluated claims remain unsupported/unverified."
                        )
                    if self._has_unnegated_term(exec_summary, self._UNVERIFIED_CONFIRMATION_RE.pattern):
                        raise CitationGroundingError(
                            "Model executive_summary asserted confirmed or officially announced facts when all claims are unsupported."
                        )
                else:
                    if not self._UNSUPPORTED_ACK_RE.search(exec_summary):
                        raise CitationGroundingError(
                            "Model executive_summary omitted unsupported claim status in a mixed-outcome report."
                        )

                unqualified_claim_id = self._find_unqualified_unsupported_sentence(
                    exec_summary, context
                )
                if unqualified_claim_id is not None:
                    raise CitationGroundingError(
                        f"Model executive_summary presented unsupported claim '{unqualified_claim_id}' as an established fact without noting it is unsupported/unverified."
                    )

            bad_unanswered_sq = self._find_unverified_no_claims_confirmation(exec_summary, context)
            if bad_unanswered_sq is not None:
                raise CitationGroundingError(
                    f"Model executive_summary asserted official announcement or confirmation for unanswered sub-question '{bad_unanswered_sq}'."
                )
            for idx, lim in enumerate(qwen_limits):
                if self._NO_CLAIMS_ASSERTION_RE.search(lim):
                    raise CitationGroundingError(
                        f"Model limitation entry [{idx}] falsely claimed no verified claims exist when valid claims are present."
                    )
            for r in built_sub_reports:
                meta = context["subq_meta"][r.sub_question_id]
                if meta["overall_status"] != "no_claims" and self._NO_CLAIMS_ASSERTION_RE.search(r.summary):
                    raise CitationGroundingError(
                        f"Sub-question '{r.sub_question_id}' summary falsely claimed no verified claims exist despite non-empty claims."
                    )

        if direct_answer is not None:
            self._validate_direct_answer_consistency(
                direct_answer=direct_answer,
                supported_count=supported_count,
                partially_supported_count=partially_supported_count,
                has_conflicts=has_conflicts,
                context=context,
            )

    def _validate_direct_answer_consistency(
        self,
        *,
        direct_answer: str,
        supported_count: int,
        partially_supported_count: int,
        has_conflicts: bool,
        context: Dict[str, Any],
    ) -> None:
        """Ensure Qwen-authored direct_answer is citation-grounded and never narrates unverified facts."""
        if not has_conflicts and self._has_affirmative_contradiction_mention(direct_answer):
            raise CitationGroundingError(
                "Model direct_answer reported contradictions/conflicts despite 0 contradicted claims."
            )

        unanswered_sq_ids = list(context.get("unanswered_sq_ids", []))
        if unanswered_sq_ids:
            bad_sq = self._find_unverified_no_claims_confirmation(direct_answer, context)
            if bad_sq is not None:
                raise CitationGroundingError(
                    f"Model direct_answer asserted official announcement or confirmation for unanswered sub-question '{bad_sq}'."
                )

        if (supported_count + partially_supported_count) == 0:
            if not self._DIRECT_ANSWER_UNVERIFIED_ACK_RE.search(direct_answer):
                raise CitationGroundingError(
                    "Model direct_answer failed to acknowledge that a reliable answer could not be established when no claims are supported or partially supported."
                )
            if self._BLANKET_ALL_SUPPORTED_RE.search(direct_answer):
                raise CitationGroundingError(
                    "Model direct_answer overstated support when no supported or partially supported claims exist."
                )
            if self._has_unnegated_term(direct_answer, self._UNVERIFIED_CONFIRMATION_RE.pattern):
                raise CitationGroundingError(
                    "Model direct_answer asserted confirmed or officially announced facts without verified support."
                )
            unqualified_id = self._find_unqualified_unsupported_sentence(
                direct_answer,
                context,
                statuses=("unsupported", "contradicted", "failed"),
            )
            if unqualified_id is not None:
                raise CitationGroundingError(
                    f"Model direct_answer presented unverified claim '{unqualified_id}' as an established fact."
                )
            return

        if self._NO_CLAIMS_ASSERTION_RE.search(direct_answer):
            raise CitationGroundingError(
                "Model direct_answer falsely claimed no verified claims exist when valid claims are present."
            )
        if self._NO_SUPPORT_ASSERTION_RE.search(direct_answer):
            raise CitationGroundingError(
                "Model direct_answer denied support despite supported or partially_supported claims existing."
            )
        valid_sup_ids = set(context.get("all_valid_sup", []))
        cited_in_answer = set(self._SOURCE_ID_PATTERN.findall(direct_answer))
        if valid_sup_ids and not (cited_in_answer & valid_sup_ids):
            raise CitationGroundingError(
                "Model direct_answer must attach at least one valid supporting source citation (SRC-*)."
            )
        if partially_supported_count > 0 and supported_count == 0 and self._BLANKET_ALL_SUPPORTED_RE.search(
            direct_answer
        ):
            raise CitationGroundingError(
                "Model direct_answer overstated complete support when only partially supported findings exist."
            )
        if not context["all_claims_resolved"] and self._BLANKET_ALL_SUPPORTED_RE.search(direct_answer):
            raise CitationGroundingError(
                "Model direct_answer overstated complete resolution despite unresolved or unanswered items."
            )
        unqualified_id = self._find_unqualified_unsupported_sentence(
            direct_answer,
            context,
            statuses=("unsupported", "contradicted", "failed"),
        )
        if unqualified_id is not None:
            raise CitationGroundingError(
                f"Model direct_answer presented unverified claim '{unqualified_id}' as an established fact without qualification."
            )

    def _validate_text_id_references(
        self,
        text: str,
        *,
        location: str,
        valid_source_ids: Set[str],
        valid_claim_ids: Set[str],
        valid_subq_ids: Set[str],
    ) -> None:
        bad_src = set(self._SOURCE_ID_PATTERN.findall(text)) - valid_source_ids
        if bad_src:
            raise CitationGroundingError(
                f"{location} referenced invalid/unrelated source ID(s): {sorted(bad_src)}."
            )
        bad_clm = set(self._CLAIM_ID_PATTERN.findall(text)) - valid_claim_ids
        if bad_clm:
            raise CitationGroundingError(
                f"{location} referenced invalid/wrong-scope claim ID(s): {sorted(bad_clm)}."
            )
        bad_sub = set(self._SUBQ_ID_PATTERN.findall(text)) - valid_subq_ids
        if bad_sub:
            raise CitationGroundingError(
                f"{location} referenced unknown sub-question ID(s): {sorted(bad_sub)}."
            )

    def _validate_and_build_qwen_report(
        self,
        raw_json: Any,
        original_query: str,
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
        valid_claim_set = set(context["valid_claim_ids"])
        valid_subq_set = set(context["subq_order"])
        valid_map_sources = set(source_map.keys())

        validated_direct_answer: Optional[str] = None
        if "direct_answer" in raw_json and raw_json["direct_answer"] is not None:
            raw_direct = raw_json["direct_answer"]
            if not isinstance(raw_direct, str) or not raw_direct.strip():
                raise CitationGroundingError(
                    "Model synthesis 'direct_answer' must be a non-empty string when provided."
                )
            validated_direct_answer = raw_direct.strip()
            self._validate_text_id_references(
                validated_direct_answer,
                location="Direct answer",
                valid_source_ids=valid_all_set,
                valid_claim_ids=valid_claim_set,
                valid_subq_ids=valid_subq_set,
            )

        self._validate_text_id_references(
            exec_summary,
            location="Executive summary",
            valid_source_ids=valid_all_set,
            valid_claim_ids=valid_claim_set,
            valid_subq_ids=valid_subq_set,
        )

        subq_meta = context["subq_meta"]
        has_legacy_reports = "sub_question_reports" in raw_json
        has_narrative_map = "sub_question_summaries" in raw_json

        if not has_legacy_reports and has_narrative_map:
            raw_sq_map = raw_json.get("sub_question_summaries")
            if not isinstance(raw_sq_map, dict):
                raise CitationGroundingError("'sub_question_summaries' must be an object mapping sub_question_id -> summary.")
            extra_sqs = set(raw_sq_map.keys()) - set(subq_meta.keys())
            if extra_sqs:
                raise CitationGroundingError(
                    f"Synthesized report referenced unknown sub_question_id(s): {sorted(extra_sqs)}."
                )
            missing_sqs = set(subq_meta.keys()) - set(raw_sq_map.keys())
            if missing_sqs:
                raise CitationGroundingError(
                    f"Synthesized report missing sub_question_id(s): {sorted(missing_sqs)}."
                )

            built_sub_reports: List[SubQuestionReport] = []
            for sq_id in context["subq_order"]:
                meta = subq_meta[sq_id]
                summary = raw_sq_map.get(sq_id)
                if not isinstance(summary, str) or not summary.strip():
                    raise CitationGroundingError(
                        f"Sub-question '{sq_id}' missing non-empty summary."
                    )
                self._validate_text_id_references(
                    summary,
                    location=f"Sub-question '{sq_id}' summary",
                    valid_source_ids=set(meta["valid_cited_ids"]),
                    valid_claim_ids=set(meta["claim_ids"]),
                    valid_subq_ids=valid_subq_set,
                )
                built_sub_reports.append(
                    SubQuestionReport(
                        sub_question_id=sq_id,
                        question_text=meta["question_text"],
                        claim_ids=meta["claim_ids"],
                        summary=summary.strip(),
                        overall_status=meta["overall_status"],
                        average_confidence=meta["average_confidence"],
                        cited_source_ids=list(meta["valid_cited_ids"]),
                    )
                )

            merged_conflicts = list(context["conflicts"])
            merged_limits = list(context["limitations"])
            final_top_citations = list(context["all_valid_citations"])
            self._validate_semantic_consistency(
                exec_summary=exec_summary.strip(),
                built_sub_reports=built_sub_reports,
                qwen_conflicts=merged_conflicts,
                qwen_limits=merged_limits,
                context=context,
                direct_answer=validated_direct_answer,
            )
            return self._finalize_report(
                original_query=original_query,
                direct_answer=validated_direct_answer,
                executive_summary=exec_summary.strip(),
                sub_reports=built_sub_reports,
                unresolved_conflicts=merged_conflicts,
                cited_source_ids=final_top_citations,
                limitations=merged_limits,
                claims=claims,
                source_map=source_map,
                context=context,
                overall_conf=overall_conf,
                overall_label=overall_label,
                synthesis_mode="qwen",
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
        for sq_id in context["subq_order"]:
            meta = subq_meta[sq_id]
            q_item = qwen_sq_by_id[sq_id]

            summary = q_item.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise CitationGroundingError(
                    f"Sub-question '{sq_id}' missing non-empty 'summary'."
                )

            if "overall_status" in q_item and q_item["overall_status"] != meta["overall_status"]:
                raise CitationGroundingError(
                    f"Model changed status for '{sq_id}' from '{meta['overall_status']}' "
                    f"to '{q_item['overall_status']}'."
                )

            expected_sq_claims = set(meta["claim_ids"])
            if "claim_ids" in q_item:
                raw_claim_ids = q_item["claim_ids"]
                if not isinstance(raw_claim_ids, list) or not all(
                    isinstance(x, str) for x in raw_claim_ids
                ):
                    raise CitationGroundingError(f"Invalid 'claim_ids' in '{sq_id}'.")
                if set(raw_claim_ids) != expected_sq_claims or len(raw_claim_ids) != len(
                    meta["claim_ids"]
                ):
                    raise CitationGroundingError(
                        f"Sub-question '{sq_id}' altered claim_ids from {meta['claim_ids']} to {raw_claim_ids}."
                    )

            valid_sq_sup = set(meta["supporting_ids"])
            valid_sq_con = set(meta["contradicting_ids"])
            valid_sq_all = set(meta["valid_cited_ids"])

            # Validate inline SRC-*, CLM-*, and SUB-* IDs inside summary prose
            self._validate_text_id_references(
                summary,
                location=f"Sub-question '{sq_id}' summary",
                valid_source_ids=valid_sq_all,
                valid_claim_ids=expected_sq_claims,
                valid_subq_ids=valid_subq_set,
            )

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
        for conflict_text in qwen_conflicts:
            self._validate_text_id_references(
                conflict_text,
                location="Unresolved conflict entry",
                valid_source_ids=valid_all_set,
                valid_claim_ids=valid_claim_set,
                valid_subq_ids=valid_subq_set,
            )
        merged_conflicts = context["conflicts"] if context["conflicts"] else qwen_conflicts

        qwen_limits = raw_json.get("limitations", [])
        if not isinstance(qwen_limits, list) or not all(isinstance(x, str) for x in qwen_limits):
            raise CitationGroundingError("'limitations' must be a list of strings.")
        for lim_text in qwen_limits:
            self._validate_text_id_references(
                lim_text,
                location="Limitation entry",
                valid_source_ids=valid_map_sources,
                valid_claim_ids=valid_claim_set,
                valid_subq_ids=valid_subq_set,
            )
        merged_limits = self._dedup_preserve(context["limitations"] + qwen_limits)

        final_top_citations = (
            self._dedup_preserve(raw_top_citations)
            if raw_top_citations
            else list(context["all_valid_citations"])
        )

        self._validate_semantic_consistency(
            exec_summary=exec_summary.strip(),
            built_sub_reports=built_sub_reports,
            qwen_conflicts=qwen_conflicts,
            qwen_limits=qwen_limits,
            context=context,
            direct_answer=validated_direct_answer,
        )

        return self._finalize_report(
            original_query=original_query,
            direct_answer=validated_direct_answer,
            executive_summary=exec_summary.strip(),
            sub_reports=built_sub_reports,
            unresolved_conflicts=merged_conflicts,
            cited_source_ids=final_top_citations,
            limitations=merged_limits,
            claims=claims,
            source_map=source_map,
            context=context,
            overall_conf=overall_conf,
            overall_label=overall_label,
            synthesis_mode="qwen",
        )

    def _synthesize_deterministic(
        self,
        original_query: str,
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

        for sq_id in context["subq_order"]:
            meta = subq_meta[sq_id]
            summary = self._format_deterministic_subq_summary(sq_id, meta, source_map)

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

        status_counts = context["status_counts"]
        unanswered_sq_ids = context["unanswered_sq_ids"]
        claims_with_errors = context["claims_with_eval_errors"]

        exec_parts = [
            f"Verification report for '{original_query}' ({synthesis_mode} synthesis; outcome={context['resolution_status']}): "
            f"{len(claims)} claim(s) evaluated — "
            f"supported={status_counts['supported']}, "
            f"partially_supported={status_counts['partially_supported']}, "
            f"contradicted={status_counts['contradicted']}, "
            f"unsupported={status_counts['unsupported']}, "
            f"failed={status_counts['failed']}. "
            f"Overall heuristic confidence: {overall_conf:.2f} ({overall_label})."
        ]
        if unanswered_sq_ids:
            exec_parts.append(
                f"{len(unanswered_sq_ids)} sub-question(s) have no verified claims: {unanswered_sq_ids}."
            )
        if claims_with_errors > 0:
            exec_parts.append(
                f"{claims_with_errors} claim(s) recorded source evaluation error(s)."
            )
        if context["conflicts"]:
            exec_parts.append(f"{len(context['conflicts'])} unresolved conflict(s) remain.")
        exec_summary = " ".join(exec_parts)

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

        return self._finalize_report(
            original_query=original_query,
            direct_answer=None,
            executive_summary=exec_summary,
            sub_reports=sub_reports,
            unresolved_conflicts=list(context["conflicts"]),
            cited_source_ids=list(context["all_valid_citations"]),
            limitations=self._dedup_preserve(limitations),
            claims=claims,
            source_map=source_map,
            context=context,
            overall_conf=overall_conf,
            overall_label=overall_label,
            synthesis_mode=synthesis_mode,
        )

    @staticmethod
    def _format_deterministic_subq_summary(
        sq_id: str,
        meta: Dict[str, Any],
        source_map: Dict[str, Dict[str, Any]],
    ) -> str:
        """Render a single grounded sub-question summary deterministically from orchestrated claims."""
        sq_claims: List[OrchestratedClaimResult] = meta.get("claims", [])
        if not sq_claims:
            return (
                f"No verified claims were extracted for sub-question {sq_id} "
                f"('{meta.get('question_text', '')}'); this sub-question remains unanswered based on available evidence."
            )
        parts: List[str] = []
        for c in sq_claims:
            sup = [s for s in c.supporting_sources if s in source_map]
            con = [s for s in c.contradicting_sources if s in source_map]
            extra_bits: List[str] = []
            if c.evaluation_errors:
                extra_bits.append(f"evaluation_errors={len(c.evaluation_errors)}")
            if c.exhaustion_reason is not None:
                extra_bits.append(f"exhausted={c.exhaustion_reason.value}")
            extra = f"; {'; '.join(extra_bits)}" if extra_bits else ""
            parts.append(
                f"{c.claim_id} [{c.effective_status}, confidence={c.confidence.score:.2f} "
                f"({c.confidence.label})]: '{c.claim_text}' "
                f"(supporting={sup}, contradicting={con}{extra})."
            )
        return " ".join(parts)

    def _try_recover_omitted_subq_summaries(
        self,
        *,
        raw_json: Any,
        original_query: str,
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        overall_conf: float,
        overall_label: Literal["HIGH", "MEDIUM", "LOW"],
    ) -> Optional[SynthesizedReport]:
        """
        Attempt safe deterministic recovery when Qwen omits one or more `sub_question_summaries`
        keys after corrective retry, without relaxing ID, citation, or Phase 21 safety checks.

        Recovery is permitted only when:
        - `sub_question_summaries` is a non-empty dict with no unknown keys,
        - every omitted key is either `no_claims` OR accompanied by a non-empty `direct_answer`, and
        - the recovered JSON passes full `_validate_and_build_qwen_report()` validation.
        """
        if not isinstance(raw_json, dict) or "sub_question_reports" in raw_json:
            return None
        raw_sq_map = raw_json.get("sub_question_summaries")
        if not isinstance(raw_sq_map, dict) or not raw_sq_map:
            return None

        subq_meta = context["subq_meta"]
        if set(raw_sq_map.keys()) - set(subq_meta.keys()):
            return None
        missing_sqs = [sq_id for sq_id in context["subq_order"] if sq_id not in raw_sq_map]
        if not missing_sqs:
            return None

        has_direct_answer = isinstance(raw_json.get("direct_answer"), str) and bool(
            raw_json["direct_answer"].strip()
        )
        for sq_id in missing_sqs:
            if subq_meta[sq_id]["overall_status"] != "no_claims" and not has_direct_answer:
                return None

        recovered_sq_map = dict(raw_sq_map)
        for sq_id in missing_sqs:
            recovered_sq_map[sq_id] = self._format_deterministic_subq_summary(
                sq_id, subq_meta[sq_id], source_map
            )

        recovered_json = dict(raw_json)
        recovered_json["sub_question_summaries"] = recovered_sq_map
        recovered_report = self._validate_and_build_qwen_report(
            raw_json=recovered_json,
            original_query=original_query,
            claims=claims,
            source_map=source_map,
            context=context,
            overall_conf=overall_conf,
            overall_label=overall_label,
        )
        recovery_note = (
            f"Omitted sub-question summary key(s) {missing_sqs} in LLM synthesis output "
            "were deterministically filled from grounded orchestration data."
        )
        if recovery_note not in recovered_report.limitations:
            recovered_report.limitations.append(recovery_note)
        recovered_report.formatted_report = self.render_report_markdown(recovered_report)
        return recovered_report

    @staticmethod
    def _format_claim_statement(claim: OrchestratedClaimResult, source_map: Dict[str, Dict[str, Any]]) -> str:
        """Render a single verified claim sentence with grounded [SRC-*] citations (no claim-ID clutter)."""
        text = claim.claim_text.strip().rstrip(".")
        sup = [s for s in claim.supporting_sources if s in source_map]
        cit_part = f" [{', '.join(sup)}]" if sup else ""
        return f"{text}{cit_part}."

    @staticmethod
    def _summarize_question_topic(question_text: str, max_words: int = 10) -> str:
        """Condense a sub-question prompt into a short grounded topic phrase."""
        cleaned = re.sub(r"\([^)]*\)", "", question_text or "").strip().rstrip("?.!").strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            return ""
        stripped = re.sub(
            r"^(?:"
            r"what\s+(?:are|is|were|was)\s+(?:the\s+)?(?:major\s+|main\s+|key\s+)?"
            r"|how\s+(?:do|does|did|can|could|should|to)\s+"
            r"|when\s+(?:was|were|is|are|did|should|do)\s+"
            r"|why\s+(?:do|does|is|are|did)\s+"
            r"|in\s+what\s+scenarios\s+(?:might|could|should|would|do)\s+(?:a\s+|an\s+|the\s+)?"
            r"|which\s+"
            r")",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        topic = stripped or cleaned
        topic = re.sub(
            r"\b(?:in\s+terms\s+of|compared\s+to|for\s+their\s+application)\b",
            "",
            topic,
            flags=re.IGNORECASE,
        )
        topic = re.sub(r"\s+", " ", topic).strip(" ,;:-")
        words = topic.split()
        if len(words) > max_words:
            topic = " ".join(words[:max_words]).rstrip(" ,;:-") + "..."
        return topic

    @classmethod
    def _build_deterministic_direct_answer(
        cls,
        *,
        original_query: str,
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
    ) -> str:
        """
        Build a concise, readable Direct Answer leading with supported/partially_supported
        findings and [SRC-*] citations, plus brief topic-level caveats for unanswered gaps.
        """
        subq_meta = context["subq_meta"]
        unanswered_sq_ids = list(context.get("unanswered_sq_ids", []))
        supported_claims = [c for c in claims if c.effective_status == "supported"]
        partial_claims = [c for c in claims if c.effective_status == "partially_supported"]
        unsupported_claims = [c for c in claims if c.effective_status == "unsupported"]
        contradicted_claims = [c for c in claims if c.effective_status == "contradicted"]
        failed_claims = [c for c in claims if c.effective_status == "failed"]

        if not supported_claims and not partial_claims:
            if not claims:
                return (
                    f"A reliable answer to '{original_query}' could not be established because "
                    "no usable sources or verified claims were retrieved."
                )
            gap_bits: List[str] = []
            if unsupported_claims:
                gap_bits.append(
                    f"{len(unsupported_claims)} evaluated claim(s) lacked sufficient corroborating evidence (unsupported)"
                )
            if contradicted_claims:
                gap_bits.append(
                    f"{len(contradicted_claims)} claim(s) had contradicting evidence"
                )
            if failed_claims:
                gap_bits.append(
                    f"{len(failed_claims)} claim(s) failed verification"
                )
            if unanswered_sq_ids:
                gap_bits.append(
                    f"{len(unanswered_sq_ids)} sub-question(s) ({', '.join(unanswered_sq_ids)}) retrieved no claims"
                )
            reason_clause = "; ".join(gap_bits) if gap_bits else "no verified evidence was established"
            return (
                f"A reliable answer to '{original_query}' could not be established from the retrieved evidence: "
                f"{reason_clause}. Because no claims were supported or partially supported, no factual answer can be stated."
            )

        paragraphs: List[str] = []
        answer_blocks: List[str] = []
        if supported_claims:
            answer_blocks.append(
                " ".join(cls._format_claim_statement(c, source_map) for c in supported_claims)
            )

        if partial_claims:
            part_text = " ".join(cls._format_claim_statement(c, source_map) for c in partial_claims)
            if supported_claims:
                answer_blocks.append(
                    f"Partially supported evidence (single-source or incomplete evaluation) indicates: {part_text}"
                )
            else:
                answer_blocks.append(
                    f"Available evidence provides only a partial answer (partially supported findings): {part_text}"
                )

        paragraphs.append(" ".join(answer_blocks))

        caveats: List[str] = []
        if unanswered_sq_ids:
            no_ev_labels: List[str] = []
            for sq_id in unanswered_sq_ids:
                topic = cls._summarize_question_topic(subq_meta[sq_id].get("question_text", ""))
                no_ev_labels.append(f"{sq_id} ({topic})" if topic else sq_id)
            caveats.append(
                "No usable evidence was retrieved for "
                + ", ".join(no_ev_labels)
                + "."
            )

        if unsupported_claims or failed_claims:
            unverified = unsupported_claims + failed_claims
            by_sq: Dict[str, List[str]] = {}
            for uc in unverified:
                by_sq.setdefault(uc.sub_question_id, []).append(uc.claim_id)
            sq_clauses: List[str] = []
            for sq_id, cids in by_sq.items():
                topic = cls._summarize_question_topic(subq_meta.get(sq_id, {}).get("question_text", ""))
                sq_desc = f"{sq_id} ({topic})" if topic else sq_id
                sq_clauses.append(f"{', '.join(cids)} under {sq_desc}")
            caveats.append(
                "Evaluated claim(s) "
                + "; ".join(sq_clauses)
                + " remained unsupported and are excluded from this answer."
            )

        if contradicted_claims:
            con_clauses: List[str] = []
            for cc in contradicted_claims:
                sup_c = [s for s in cc.supporting_sources if s in source_map]
                con_c = [s for s in cc.contradicting_sources if s in source_map]
                con_clauses.append(f"{cc.claim_id} (supporting={sup_c}, contradicting={con_c})")
            caveats.append(
                "Conflicting evidence prevented resolution of "
                + "; ".join(con_clauses)
                + "."
            )

        if caveats:
            paragraphs.append("Unanswered gaps (see Unanswered Questions): " + " ".join(caveats))

        return "\n\n".join(paragraphs)

    @staticmethod
    def _build_verified_findings(
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
    ) -> List[VerifiedFindingEntry]:
        """Build structured Verified Findings solely from supported and partially_supported claims."""
        subq_meta = context["subq_meta"]
        entries: List[VerifiedFindingEntry] = []
        for c in claims:
            if c.effective_status not in ("supported", "partially_supported"):
                continue
            sup = [s for s in c.supporting_sources if s in source_map]
            cit_labels: List[str] = []
            for sid in sup:
                meta = source_map.get(sid, {})
                title = str(meta.get("title") or meta.get("domain") or sid)
                url = str(meta.get("url") or "")
                cit_labels.append(f"{sid}: {title}" + (f" ({url})" if url else ""))
            entries.append(
                VerifiedFindingEntry(
                    claim_id=c.claim_id,
                    sub_question_id=c.sub_question_id,
                    question_text=str(subq_meta.get(c.sub_question_id, {}).get("question_text", "")),
                    claim_text=c.claim_text,
                    effective_status=c.effective_status,
                    confidence_score=c.confidence.score,
                    confidence_label=c.confidence.label,
                    supporting_source_ids=sup,
                    supporting_citations=cit_labels,
                )
            )
        return entries

    @staticmethod
    def _build_unanswered_questions(
        sub_reports: List[SubQuestionReport],
        context: Dict[str, Any],
    ) -> List[UnansweredQuestionEntry]:
        """
        Distinguish sub-questions with zero retrieved claims/evidence (`no_claims`) from
        sub-questions/parts where evaluated claims had insufficient or conflicting evidence.
        """
        subq_meta = context["subq_meta"]
        entries: List[UnansweredQuestionEntry] = []
        for r in sub_reports:
            sq_id = r.sub_question_id
            sq_claims: List[OrchestratedClaimResult] = subq_meta.get(sq_id, {}).get("claims", [])
            unsup_ids = [c.claim_id for c in sq_claims if c.effective_status == "unsupported"]
            con_ids = [c.claim_id for c in sq_claims if c.effective_status == "contradicted"]
            fail_ids = [c.claim_id for c in sq_claims if c.effective_status == "failed"]

            if r.overall_status == "no_claims":
                entries.append(
                    UnansweredQuestionEntry(
                        sub_question_id=sq_id,
                        question_text=r.question_text,
                        category="no_evidence_retrieved",
                        overall_status=r.overall_status,
                        reason="No usable sources or extractable claims were retrieved for this sub-question.",
                    )
                )
                continue

            if not (unsup_ids or con_ids or fail_ids):
                continue

            reason_bits: List[str] = []
            if r.overall_status == "partially_supported":
                verified_ids = [
                    c.claim_id
                    for c in sq_claims
                    if c.effective_status in ("supported", "partially_supported")
                ]
                reason_bits.append(
                    f"Only partially answered (verified={verified_ids}); remaining evaluated claim(s) could not be confirmed"
                )
            else:
                reason_bits.append(
                    "Claims were retrieved and evaluated, but none were established with sufficient supporting evidence"
                )
            if unsup_ids:
                reason_bits.append(f"unsupported claims={unsup_ids} (no supporting citations verified)")
            if con_ids:
                reason_bits.append(f"contradicted claims={con_ids} (conflicting sources)")
            if fail_ids:
                reason_bits.append(f"failed claims={fail_ids}")
            exhausted = [
                f"{c.claim_id}:{c.exhaustion_reason.value}"
                for c in sq_claims
                if c.exhaustion_reason is not None
            ]
            if exhausted:
                reason_bits.append(f"retry_exhausted={exhausted}")

            entries.append(
                UnansweredQuestionEntry(
                    sub_question_id=sq_id,
                    question_text=r.question_text,
                    category="insufficient_evidence",
                    overall_status=r.overall_status,
                    reason="; ".join(reason_bits) + ".",
                    unsupported_claim_ids=unsup_ids,
                    contradicted_claim_ids=con_ids,
                    failed_claim_ids=fail_ids,
                )
            )
        return entries

    def _finalize_report(
        self,
        *,
        original_query: str,
        direct_answer: Optional[str] = None,
        executive_summary: str,
        sub_reports: List[SubQuestionReport],
        unresolved_conflicts: List[str],
        cited_source_ids: List[str],
        limitations: List[str],
        claims: List[OrchestratedClaimResult],
        source_map: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        overall_conf: float,
        overall_label: Literal["HIGH", "MEDIUM", "LOW"],
        synthesis_mode: Literal["qwen", "deterministic_fallback", "mock"],
    ) -> SynthesizedReport:
        status_counts = context["status_counts"]
        unanswered_sq_ids = list(context["unanswered_sq_ids"])
        total_sqs = len(context["subq_order"])
        answered_sqs = total_sqs - len(unanswered_sq_ids)

        if not claims:
            outcome_text = (
                f"Verification incomplete for '{original_query}': 0 verified claims were produced across {total_sqs} sub-question(s)."
            )
        elif context["verification_succeeded"]:
            outcome_text = (
                f"All {len(claims)} claim(s) across {total_sqs} sub-question(s) verified cleanly without unresolved errors or unanswered sub-questions."
            )
        else:
            active_counts = [
                f"{k}={v}"
                for k, v in (
                    ("supported", status_counts["supported"]),
                    ("partially_supported", status_counts["partially_supported"]),
                    ("contradicted", status_counts["contradicted"]),
                    ("unsupported", status_counts["unsupported"]),
                    ("failed", status_counts["failed"]),
                )
                if v > 0
            ]
            unresolved_reasons: List[str] = []
            if context["retry_exhausted_count"] > 0:
                unresolved_reasons.append(f"retry_exhausted={context['retry_exhausted_count']}")
            if len(unanswered_sq_ids) > 0:
                unresolved_reasons.append(f"unanswered_sub_questions={len(unanswered_sq_ids)}")
            if context["claims_with_eval_errors"] > 0:
                unresolved_reasons.append(f"claims_with_evaluation_errors={context['claims_with_eval_errors']}")
            summary_parts = active_counts + unresolved_reasons
            outcome_text = (
                f"Completed with unresolved items ({context['resolution_status']}): "
                + ", ".join(summary_parts)
                + "."
            )

        overall_verification_outcome: Dict[str, Any] = {
            "resolution_status": context["resolution_status"],
            "verification_succeeded": context["verification_succeeded"],
            "all_claims_resolved": context["all_claims_resolved"],
            "total_claims": len(claims),
            "status_counts": dict(status_counts),
            "total_sub_questions": total_sqs,
            "answered_sub_questions": answered_sqs,
            "unanswered_sub_questions": context["unanswered_sub_questions_count"],
            "unanswered_sub_question_ids": unanswered_sq_ids,
            "claims_with_evaluation_errors": context["claims_with_eval_errors"],
            "total_evaluation_errors": context["total_eval_errors"],
            "retry_exhausted": context["retry_exhausted_count"],
            "unresolved_contradictions": status_counts["contradicted"],
            "summary_text": outcome_text,
        }

        # Key Findings strictly from supported or partially_supported claims
        key_findings: List[str] = []
        for c in claims:
            if c.effective_status in ("supported", "partially_supported"):
                sup = [s for s in c.supporting_sources if s in source_map]
                key_findings.append(
                    f"[{c.claim_id} | {c.sub_question_id} | {c.effective_status} | "
                    f"confidence={c.confidence.score:.2f} {c.confidence.label}] "
                    f"{c.claim_text} (supporting={sup})"
                )

        # Claim-level Evidence
        claim_evidence: List[ClaimEvidenceEntry] = []
        claims_by_source: Dict[str, List[str]] = {}
        for c in claims:
            sup = [s for s in c.supporting_sources if s in source_map]
            con = [s for s in c.contradicting_sources if s in source_map]
            unrel = [s for s in c.unrelated_sources if s in source_map]
            for sid in self._dedup_preserve(sup + con):
                claims_by_source.setdefault(sid, []).append(c.claim_id)

            claim_evidence.append(
                ClaimEvidenceEntry(
                    claim_id=c.claim_id,
                    sub_question_id=c.sub_question_id,
                    claim_text=c.claim_text,
                    origin_source_id=c.origin_source_id,
                    alternate_origin_source_ids=list(c.alternate_origin_source_ids),
                    effective_status=c.effective_status,
                    final_state=c.final_state.value,
                    confidence_score=c.confidence.score,
                    confidence_label=c.confidence.label,
                    confidence_basis=c.confidence.breakdown.confidence_basis,
                    supporting_source_ids=sup,
                    contradicting_source_ids=con,
                    unrelated_source_ids=unrel,
                    verified_evidence=list(c.verified_evidence),
                    dispatched_retries=c.dispatched_retries,
                    exhaustion_reason=c.exhaustion_reason.value if c.exhaustion_reason else None,
                    evaluation_error_count=len(c.evaluation_errors),
                )
            )

        # Source Citations (only valid cited supporting/contradicting sources)
        source_citations: List[SourceCitationEntry] = []
        for sid in cited_source_ids:
            meta = source_map.get(sid, {})
            source_citations.append(
                SourceCitationEntry(
                    source_id=sid,
                    title=str(meta.get("title", "")),
                    domain=str(meta.get("domain", "")),
                    url=str(meta.get("url", "")),
                    published_date=meta.get("published_date"),
                    is_independent=meta.get("is_independent"),
                    cited_by_claims=self._dedup_preserve(claims_by_source.get(sid, [])),
                )
            )

        resolved_direct_answer = (
            direct_answer.strip()
            if isinstance(direct_answer, str) and direct_answer.strip()
            else self._build_deterministic_direct_answer(
                original_query=original_query,
                claims=claims,
                source_map=source_map,
                context=context,
            )
        )
        verified_findings = self._build_verified_findings(claims, source_map, context)
        unanswered_questions = self._build_unanswered_questions(sub_reports, context)

        # Confidence Assessment
        basis_counts: Dict[str, int] = {
            "measured": 0,
            "partial_fallback": 0,
            "mostly_fallback": 0,
        }
        for c in claims:
            basis = c.confidence.breakdown.confidence_basis
            basis_counts[basis] = basis_counts.get(basis, 0) + 1

        confidence_assessment: Dict[str, Any] = {
            "overall_score": overall_conf,
            "overall_label": overall_label,
            "per_sub_question": {
                r.sub_question_id: {
                    "average_confidence": r.average_confidence,
                    "overall_status": r.overall_status,
                }
                for r in sub_reports
            },
            "basis_counts": basis_counts,
            "heuristic_disclaimer": (
                "Confidence scores reflect structured evidence heuristics (agreement, domain diversity, "
                "domain authority heuristic, recency, retrieval signal), not probabilities of factual correctness."
            ),
            "assessment_text": (
                f"Overall heuristic confidence is {overall_conf:.2f} ({overall_label}) across {len(claims)} claim(s). "
                f"Confidence basis breakdown: measured={basis_counts['measured']}, "
                f"partial_fallback={basis_counts['partial_fallback']}, mostly_fallback={basis_counts['mostly_fallback']}."
            ),
        }

        # Unresolved Claims
        unresolved_claims: List[UnresolvedClaimEntry] = []
        for c in claims:
            reasons: List[str] = []
            if c.effective_status == "contradicted":
                reasons.append("contradicting_evidence")
            elif c.effective_status == "unsupported":
                reasons.append("insufficient_supporting_evidence")
            elif c.effective_status == "failed":
                reasons.append("verification_failed")
            if c.exhaustion_reason is not None:
                reasons.append(f"retry_exhausted:{c.exhaustion_reason.value}")
            if c.evaluation_errors:
                reasons.append(f"evaluation_errors:{len(c.evaluation_errors)}")

            if reasons:
                unresolved_claims.append(
                    UnresolvedClaimEntry(
                        claim_id=c.claim_id,
                        sub_question_id=c.sub_question_id,
                        claim_text=c.claim_text,
                        effective_status=c.effective_status,
                        final_state=c.final_state.value,
                        confidence_score=c.confidence.score,
                        confidence_label=c.confidence.label,
                        reasons=reasons,
                        supporting_source_ids=[
                            s for s in c.supporting_sources if s in source_map
                        ],
                        contradicting_source_ids=[
                            s for s in c.contradicting_sources if s in source_map
                        ],
                        evaluation_error_count=len(c.evaluation_errors),
                    )
                )

        formatted_report = self._render_markdown_report(
            original_query=original_query,
            direct_answer=resolved_direct_answer,
            executive_summary=executive_summary,
            overall_verification_outcome=overall_verification_outcome,
            sub_reports=sub_reports,
            verified_findings=verified_findings,
            unanswered_questions=unanswered_questions,
            key_findings=key_findings,
            claim_evidence=claim_evidence,
            source_citations=source_citations,
            confidence_assessment=confidence_assessment,
            unresolved_claims=unresolved_claims,
            unresolved_conflicts=unresolved_conflicts,
            limitations=limitations,
        )

        return SynthesizedReport.model_validate(
            {
                "original_query": original_query,
                "direct_answer": resolved_direct_answer,
                "executive_summary": executive_summary,
                "overall_confidence": overall_conf,
                "overall_confidence_label": overall_label,
                "sub_question_reports": [r.model_dump() for r in sub_reports],
                "unresolved_conflicts": unresolved_conflicts,
                "cited_source_ids": cited_source_ids,
                "synthesis_mode": synthesis_mode,
                "limitations": limitations,
                "overall_verification_outcome": overall_verification_outcome,
                "verified_findings": [vf.model_dump() for vf in verified_findings],
                "unanswered_questions": [uq.model_dump() for uq in unanswered_questions],
                "key_findings": key_findings,
                "claim_evidence": [e.model_dump() for e in claim_evidence],
                "source_citations": [s.model_dump() for s in source_citations],
                "confidence_assessment": confidence_assessment,
                "unresolved_claims": [u.model_dump() for u in unresolved_claims],
                "formatted_report": formatted_report,
            }
        )

    @classmethod
    def render_report_markdown(cls, report: SynthesizedReport) -> str:
        """Render SynthesizedReport.formatted_report deterministically from its structured fields."""
        return cls._render_markdown_report(
            original_query=report.original_query,
            direct_answer=report.direct_answer,
            executive_summary=report.executive_summary,
            overall_verification_outcome=report.overall_verification_outcome,
            sub_reports=report.sub_question_reports,
            verified_findings=report.verified_findings,
            unanswered_questions=report.unanswered_questions,
            key_findings=report.key_findings,
            claim_evidence=report.claim_evidence,
            source_citations=report.source_citations,
            confidence_assessment=report.confidence_assessment,
            unresolved_claims=report.unresolved_claims,
            unresolved_conflicts=report.unresolved_conflicts,
            limitations=report.limitations,
        )

    @classmethod
    def synchronize_report_state(
        cls,
        report: SynthesizedReport,
        *,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Synchronize SynthesizedReport fields and formatted_report after downstream
        pipeline overrides (e.g. empty_retrieval or appended search/extraction notes).
        """
        summary_dict = summary or {}
        if summary_dict.get("empty_retrieval") and not report.verified_findings:
            report.direct_answer = (
                f"A reliable answer to '{report.original_query}' could not be established because "
                "no usable sources or verified claims were retrieved."
            )
            outcome = dict(report.overall_verification_outcome or {})
            total_sqs = int(outcome.get("total_sub_questions", len(report.sub_question_reports)))
            outcome["resolution_status"] = str(summary_dict.get("resolution_status", "incomplete"))
            outcome["verification_succeeded"] = bool(summary_dict.get("verification_succeeded", False))
            outcome["all_claims_resolved"] = bool(summary_dict.get("all_claims_resolved", False))
            outcome["summary_text"] = (
                f"Verification incomplete for '{report.original_query}': "
                f"0 usable claims verified across {total_sqs} sub-question(s) (empty retrieval)."
            )
            report.overall_verification_outcome = outcome

        search_errors_by_sq: Dict[str, str] = {}
        for s_err in summary_dict.get("search_errors", []) or []:
            if isinstance(s_err, dict):
                sq_ref = str(s_err.get("sub_question_id", "")).strip()
                if sq_ref:
                    search_errors_by_sq[sq_ref] = str(s_err.get("status", "provider_error"))

        if search_errors_by_sq and report.unanswered_questions:
            for uq in report.unanswered_questions:
                if uq.category == "no_evidence_retrieved" and uq.sub_question_id in search_errors_by_sq:
                    err_tag = f"Search retrieval failed ({search_errors_by_sq[uq.sub_question_id]})."
                    if err_tag not in uq.reason:
                        uq.reason = f"{uq.reason.rstrip()} {err_tag}".strip()

        report.limitations = cls._dedup_preserve(report.limitations)
        report.formatted_report = cls.render_report_markdown(report)

    @staticmethod
    def _render_markdown_report(
        *,
        original_query: str,
        direct_answer: str,
        executive_summary: str,
        overall_verification_outcome: Dict[str, Any],
        sub_reports: List[SubQuestionReport],
        verified_findings: List[VerifiedFindingEntry],
        unanswered_questions: List[UnansweredQuestionEntry],
        key_findings: List[str],
        claim_evidence: List[ClaimEvidenceEntry],
        source_citations: List[SourceCitationEntry],
        confidence_assessment: Dict[str, Any],
        unresolved_claims: List[UnresolvedClaimEntry],
        unresolved_conflicts: List[str],
        limitations: List[str],
    ) -> str:
        lines: List[str] = [
            f"# FactForge Verification Report",
            f"**Query:** {original_query}",
            "",
            "## Direct Answer",
            direct_answer,
            "",
            "## Verified Findings",
        ]
        if verified_findings:
            for vf in verified_findings:
                cit_text = "; ".join(vf.supporting_citations) if vf.supporting_citations else str(vf.supporting_source_ids)
                lines.append(
                    f"- **{vf.claim_id}** (`{vf.effective_status.upper()}` | confidence=`{vf.confidence_score:.2f} {vf.confidence_label}` | `{vf.sub_question_id}`): "
                    f"{vf.claim_text}"
                )
                lines.append(f"  - Citations: {cit_text}")
        else:
            lines.append("- No supported or partially supported findings were established.")

        lines.extend(["", "## Unanswered Questions"])
        if unanswered_questions:
            no_ev_entries = [uq for uq in unanswered_questions if uq.category == "no_evidence_retrieved"]
            insuff_entries = [uq for uq in unanswered_questions if uq.category == "insufficient_evidence"]
            claim_by_id = {c.claim_id: c for c in claim_evidence}
            if no_ev_entries:
                lines.append("### Questions With No Retrieved Evidence")
                for uq in no_ev_entries:
                    lines.append(
                        f"- **{uq.sub_question_id}** (`{uq.overall_status}`): {uq.question_text} — {uq.reason}"
                    )
            if insuff_entries:
                lines.append("### Evaluated Claims / Parts With Insufficient Evidence")
                for uq in insuff_entries:
                    lines.append(
                        f"- **{uq.sub_question_id}** (`{uq.overall_status}`): {uq.question_text} — {uq.reason}"
                    )
                    for cid in uq.unsupported_claim_ids + uq.contradicted_claim_ids + uq.failed_claim_ids:
                        ce = claim_by_id.get(cid)
                        if ce is not None:
                            lines.append(
                                f"  - **{cid}** (`{ce.effective_status.upper()}` — not verified): {ce.claim_text}"
                            )
        elif not sub_reports and not claim_evidence:
            lines.append(
                "- No usable evidence or sub-question findings were retrieved for this query."
            )
        else:
            lines.append("- All sub-questions were answered with verified findings and no unsupported claims remain.")

        lines.extend(
            [
                "",
                "## Confidence and Limitations",
                f"- **Overall Heuristic Confidence:** `{confidence_assessment['overall_score']:.2f} ({confidence_assessment['overall_label']})`",
                f"- {confidence_assessment['assessment_text']}",
                f"- **Heuristic Note:** {confidence_assessment.get('heuristic_disclaimer', 'Confidence scores reflect structured evidence heuristics, not factual truth probabilities.')}",
            ]
        )
        major_lims = [
            lim
            for lim in limitations
            if "not factual truth probabilities" not in lim.lower()
            and "not probabilities of factual correctness" not in lim.lower()
        ]
        if major_lims:
            for lim in major_lims:
                lines.append(f"- {lim}")
        else:
            lines.append("- No additional major limitations recorded.")

        lines.extend(
            [
                "",
                "## Executive Summary",
                executive_summary,
                "",
                "## Overall Verification Outcome",
                f"- **Resolution Status:** {overall_verification_outcome['resolution_status']}",
                f"- **Verification Succeeded:** {overall_verification_outcome['verification_succeeded']}",
                f"- **Outcome Summary:** {overall_verification_outcome['summary_text']}",
                f"- **Unanswered Sub-questions:** {overall_verification_outcome['unanswered_sub_question_ids'] or 'None'}",
                "",
                "## Sub-question-wise Analysis",
            ]
        )

        if not sub_reports:
            lines.append("- No sub-questions were supplied.")
        else:
            for r in sub_reports:
                lines.append(
                    f"- **{r.sub_question_id}** ({r.overall_status}, avg_confidence={r.average_confidence:.2f}, "
                    f"claims={r.claim_ids}, sources={r.cited_source_ids}): {r.question_text} — {r.summary}"
                )

        lines.extend(["", "## Key Findings"])
        if key_findings:
            lines.extend(f"- {finding}" for finding in key_findings)
        else:
            lines.append("- No supported or partially supported key findings were established.")

        lines.extend(["", "## Claim-level Evidence"])
        if claim_evidence:
            for e in claim_evidence:
                lines.append(
                    f"- **{e.claim_id}** [{e.sub_question_id} | {e.effective_status} | "
                    f"{e.confidence_score:.2f} {e.confidence_label}]: {e.claim_text} "
                    f"(support={e.supporting_source_ids}, contradict={e.contradicting_source_ids}, "
                    f"unrelated={e.unrelated_source_ids}, errors={e.evaluation_error_count})"
                )
                for ev in e.verified_evidence:
                    if ev.relation in ("support", "contradict") and ev.evidence_quote:
                        lines.append(
                            f'  - Verified {ev.relation} (`{ev.source_id}`, attempt={ev.attempt_number}): "{ev.evidence_quote}"'
                        )
        else:
            lines.append("- No claims were evaluated.")

        lines.extend(["", "## Source Citations"])
        if source_citations:
            for s in source_citations:
                title = s.title or s.domain or s.source_id
                lines.append(
                    f"- **{s.source_id}**: {title} ({s.domain}) — {s.url} [cited_by={s.cited_by_claims}]"
                )
        else:
            lines.append("- No supporting or contradicting source citations were established.")

        lines.extend(["", "## Confidence Assessment", f"- {confidence_assessment['assessment_text']}"])
        if confidence_assessment.get("per_sub_question"):
            for sq_id, sq_conf in confidence_assessment["per_sub_question"].items():
                lines.append(
                    f"- {sq_id}: average={sq_conf['average_confidence']:.2f} ({sq_conf['overall_status']})"
                )

        lines.extend(["", "## Unresolved Claims"])
        if unresolved_claims:
            for u in unresolved_claims:
                lines.append(
                    f"- **{u.claim_id}** [{u.sub_question_id} | {u.effective_status} | {u.confidence_label}]: "
                    f"{u.claim_text} (reasons={u.reasons}, supporting={u.supporting_source_ids}, "
                    f"contradicting={u.contradicting_source_ids}, errors={u.evaluation_error_count})"
                )
        else:
            lines.append("- No unresolved claims remain.")
        if unresolved_conflicts:
            lines.append("- **Conflicted Claim Details:**")
            lines.extend(f"  - {conflict}" for conflict in unresolved_conflicts)

        lines.extend(["", "## Limitations"])
        if limitations:
            lines.extend(f"- {lim}" for lim in limitations)
        else:
            lines.append("- None recorded.")

        return "\n".join(lines)

    def synthesize(
        self,
        original_query: str,
        sub_questions: List[Dict[str, Any]],
        claims: Iterable[OrchestratedClaimResult | Dict[str, Any]],
        sources: Optional[Iterable[Dict[str, Any]] | Dict[str, Dict[str, Any]]] = None,
        source_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
        use_mock: Optional[bool] = None,
        resolution_summary: Optional[Dict[str, Any]] = None,
    ) -> SynthesizedReport:
        coerced_claims = self._coerce_claims(claims)
        source_map = self._build_source_map(sources, source_metadata)
        context = self._collect_claim_context(
            sub_questions,
            coerced_claims,
            source_map,
            resolution_summary=resolution_summary,
        )
        overall_conf, overall_label = self._overall_confidence_and_label(coerced_claims)

        mock_mode = self.use_mock if use_mock is None else use_mock
        if mock_mode or self.qwen is None:
            return self._synthesize_deterministic(
                original_query=original_query,
                claims=coerced_claims,
                source_map=source_map,
                context=context,
                overall_conf=overall_conf,
                overall_label=overall_label,
                synthesis_mode="mock",
            )

        user_prompt = self._build_qwen_user_prompt(
            original_query=original_query,
            claims=coerced_claims,
            source_map=source_map,
            context=context,
            overall_conf=overall_conf,
            overall_label=overall_label,
        )

        def _invoke_qwen(prompt_text: str) -> Any:
            if self._supports_max_new_tokens(self.qwen.generate_json):
                return self.qwen.generate_json(
                    system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                    user_prompt=prompt_text,
                    max_new_tokens=self._SYNTHESIS_MAX_NEW_TOKENS,
                )
            return self.qwen.generate_json(
                system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                user_prompt=prompt_text,
            )

        try:
            raw_json = _invoke_qwen(user_prompt)
            try:
                return self._validate_and_build_qwen_report(
                    raw_json=raw_json,
                    original_query=original_query,
                    claims=coerced_claims,
                    source_map=source_map,
                    context=context,
                    overall_conf=overall_conf,
                    overall_label=overall_label,
                )
            except CitationGroundingError as first_val_err:
                sup_c = int(context["status_counts"].get("supported", 0))
                part_c = int(context["status_counts"].get("partially_supported", 0))
                unsup_c = int(context["status_counts"].get("unsupported", 0))
                remedy_bits: List[str] = []
                if part_c > 0:
                    remedy_bits.append(
                        f"Since partially_supported={part_c} > 0, start executive_summary with a clear sentence "
                        "using the exact words 'partially supported' (e.g., '<N> claim(s) are partially supported...')."
                    )
                if sup_c == 0 and part_c == 0 and unsup_c > 0:
                    remedy_bits.append(
                        f"Since all {unsup_c} claim(s) are unsupported, state explicitly that all evaluated claims remain unsupported/unverified "
                        "and do NOT narrate claim assertions as verified facts."
                    )
                elif unsup_c > 0:
                    remedy_bits.append(
                        "Distinguish verified findings from unsupported claims clearly by labeling unsupported claims as 'unsupported'."
                    )
                if context["unanswered_sq_ids"]:
                    remedy_bits.append(
                        f"State clearly that {context['unanswered_sq_ids']} remained unanswered/unverified with zero claims — "
                        "NEVER describe them as officially announced or confirmed."
                    )
                if "direct_answer" in str(first_val_err).lower():
                    remedy_bits.append(
                        "Ensure direct_answer cites valid supporting [SRC-*] IDs ONLY for supported/partially_supported claims, "
                        "excludes unsupported assertions from factual prose, and states if no reliable answer could be established."
                    )
                if "missing sub_question_id" in str(first_val_err):
                    missing_ids_hint = [
                        sq_id for sq_id in context["subq_order"] if sq_id in str(first_val_err)
                    ] or list(context["subq_order"])
                    remedy_bits.append(
                        f"MISSING SUB-QUESTION KEY(S): Your previous response omitted {missing_ids_hint} from "
                        f"sub_question_summaries. Include EVERY required key {list(context['subq_order'])} in "
                        "sub_question_summaries with a short 1-sentence grounded summary for each."
                    )
                part_hint = (" " + " ".join(remedy_bits)) if remedy_bits else ""
                retry_prompt = (
                    f"{user_prompt}\n\n"
                    f"PREVIOUS SYNTHESIS VALIDATION ERROR:\n{first_val_err}\n"
                    "CORRECTION REQUIRED: Rewrite executive_summary and sub_question_summaries so they strictly "
                    "satisfy EVERY status count and rule above (do NOT say zero/no verified claims exist when "
                    f"claims exist).{part_hint}"
                )
                retry_json = _invoke_qwen(retry_prompt)
                try:
                    return self._validate_and_build_qwen_report(
                        raw_json=retry_json,
                        original_query=original_query,
                        claims=coerced_claims,
                        source_map=source_map,
                        context=context,
                        overall_conf=overall_conf,
                        overall_label=overall_label,
                    )
                except CitationGroundingError as retry_val_err:
                    if "missing sub_question_id" in str(retry_val_err):
                        recovered = self._try_recover_omitted_subq_summaries(
                            raw_json=retry_json,
                            original_query=original_query,
                            claims=coerced_claims,
                            source_map=source_map,
                            context=context,
                            overall_conf=overall_conf,
                            overall_label=overall_label,
                        )
                        if recovered is not None:
                            return recovered
                    raise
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
                claims=coerced_claims,
                source_map=source_map,
                context=context,
                overall_conf=overall_conf,
                overall_label=overall_label,
                synthesis_mode="deterministic_fallback",
                fallback_reason=f"{type(exc).__name__}: {exc}",
            )
