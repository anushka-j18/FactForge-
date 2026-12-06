from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4
import json

from .schemas import OrchestrationRunResult


class ReportExporter:
    """
    Exports a completed OrchestrationRunResult into a unique per-run directory
    containing:
    - report.md (13-section readable Markdown verification report)
    - report.json (structured JSON verification artifact)
    - report.pdf (clean PDF rendered via markdown-it-py + PyMuPDF when available)
    """

    DEFAULT_REPORT_ROOT = Path(__file__).resolve().parents[2] / "reports"

    @staticmethod
    def generate_run_id(now: Optional[datetime] = None) -> str:
        ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
        return f"run_{ts}_{uuid4().hex[:6]}"

    @classmethod
    def render_markdown(
        cls,
        result: OrchestrationRunResult,
        *,
        run_id: str,
        generated_at: str,
    ) -> str:
        summary = result.summary or {}
        report = result.synthesized_report
        models_used = result.models_used or summary.get("models_used") or {}

        subq_by_id: Dict[str, Dict[str, Any]] = {
            str(sq.get("sub_question_id", "")): sq
            for sq in result.sub_questions
            if isinstance(sq, dict)
        }
        sources_by_id: Dict[str, Dict[str, Any]] = {
            str(src.get("source_id", "")): src
            for src in result.sources_metadata
            if isinstance(src, dict)
        }
        extracted_by_id: Dict[str, Dict[str, Any]] = {
            str(clm.get("claim_id", "")): clm
            for clm in result.extracted_claims_metadata
            if isinstance(clm, dict)
        }
        search_errors_by_sq: Dict[str, Dict[str, Any]] = {}
        for s_err in summary.get("search_errors", []) or []:
            if isinstance(s_err, dict):
                sq_ref = str(s_err.get("sub_question_id", "")).strip()
                if sq_ref:
                    search_errors_by_sq[sq_ref] = s_err
        claim_by_id = {c.claim_id: c for c in result.claims}

        overall_conf = float(
            summary.get(
                "overall_confidence",
                report.overall_confidence if report is not None else 0.0,
            )
        )
        overall_label = str(
            summary.get(
                "overall_confidence_label",
                report.overall_confidence_label if report is not None else "LOW",
            )
        )

        # Direct Answer resolution (prefer synthesized direct_answer; deterministic fallback for legacy callers)
        if summary.get("empty_retrieval") and (report is None or not report.verified_findings):
            direct_answer_text = (
                f"A reliable answer to '{result.original_query}' could not be established because "
                "no usable sources or verified claims were retrieved."
            )
        elif report is not None and report.direct_answer.strip():
            direct_answer_text = report.direct_answer.strip()
        else:
            verified_claims = [
                c for c in result.claims if c.effective_status in ("supported", "partially_supported")
            ]
            if not verified_claims:
                direct_answer_text = (
                    f"A reliable answer to '{result.original_query}' could not be established from available evidence."
                )
            else:
                snippets = [
                    f"{c.claim_text.strip().rstrip('.')} [{', '.join(c.supporting_sources)}] ({c.claim_id})."
                    if c.supporting_sources
                    else f"{c.claim_text.strip().rstrip('.')} ({c.claim_id})."
                    for c in verified_claims
                ]
                direct_answer_text = " ".join(snippets)

        lines: List[str] = [
            "# FactForge Verification Report",
            f"- **Run ID:** `{run_id}`",
            f"- **Generated At (UTC):** `{generated_at}`",
            f"- **Execution Mode:** `{result.mode}`",
            "",
            "## 1. Original User Question",
            result.original_query or "_No query provided._",
            "",
            "## 2. Direct Answer",
            direct_answer_text,
            "",
            "## 3. Verified Findings",
        ]

        if report is not None and report.verified_findings:
            for vf in report.verified_findings:
                lines.append(
                    f"- **{vf.claim_id}** (`{vf.effective_status.upper()}` | "
                    f"confidence=`{vf.confidence_score:.2f} {vf.confidence_label}` | "
                    f"`{vf.sub_question_id}`): {vf.claim_text}"
                )
                cit_parts = []
                for sid in vf.supporting_source_ids:
                    src_meta = sources_by_id.get(sid, {})
                    title = src_meta.get("title") or src_meta.get("domain") or sid
                    url = src_meta.get("url", "")
                    cit_parts.append(f"`{sid}` ({title}" + (f" — {url})" if url else ")"))
                if cit_parts:
                    lines.append(f"  - Citations: {', '.join(cit_parts)}")
        else:
            fallback_verified = [
                c for c in result.claims if c.effective_status in ("supported", "partially_supported")
            ]
            if fallback_verified:
                for c in fallback_verified:
                    lines.append(
                        f"- **{c.claim_id}** (`{c.effective_status.upper()}` | "
                        f"confidence=`{c.confidence.score:.2f} {c.confidence.label}` | "
                        f"`{c.sub_question_id}`): {c.claim_text}"
                    )
                    if c.supporting_sources:
                        lines.append(f"  - Citations: `{c.supporting_sources}`")
            else:
                lines.append("- No supported or partially supported findings were established.")

        lines.extend(["", "## 4. Unanswered Questions"])
        unanswered_entries = list(report.unanswered_questions) if report is not None else []
        if unanswered_entries:
            no_ev = [u for u in unanswered_entries if u.category == "no_evidence_retrieved"]
            insuff = [u for u in unanswered_entries if u.category == "insufficient_evidence"]
            if no_ev:
                lines.append("### Questions With No Retrieved Evidence")
                for u in no_ev:
                    s_err = search_errors_by_sq.get(u.sub_question_id)
                    err_note = ""
                    if s_err is not None:
                        candidate = f"Search retrieval failed ({s_err.get('status', 'error')})."
                        if candidate not in u.reason:
                            err_note = f" {candidate}"
                    lines.append(
                        f"- **{u.sub_question_id}** (`{u.overall_status}`): {u.question_text} — "
                        f"{u.reason}{err_note}"
                    )
            if insuff:
                lines.append("### Evaluated Claims / Parts With Insufficient Evidence")
                for u in insuff:
                    lines.append(
                        f"- **{u.sub_question_id}** (`{u.overall_status}`): {u.question_text} — {u.reason}"
                    )
                    for cid in u.unsupported_claim_ids + u.contradicted_claim_ids + u.failed_claim_ids:
                        clm_obj = claim_by_id.get(cid)
                        if clm_obj is not None:
                            lines.append(
                                f"  - **{cid}** (`{clm_obj.effective_status.upper()}` — not verified): {clm_obj.claim_text}"
                            )
        elif result.sub_questions and not result.claims:
            lines.append("### Questions With No Retrieved Evidence")
            for sq in result.sub_questions:
                sq_id = str(sq.get("sub_question_id", ""))
                q_text = str(sq.get("question_text", ""))
                s_err = search_errors_by_sq.get(sq_id)
                err_note = (
                    f" Search retrieval failed ({s_err.get('status', 'error')})."
                    if s_err is not None
                    else ""
                )
                lines.append(
                    f"- **{sq_id}** (`no_claims`): {q_text} — No usable claims or evidence were retrieved.{err_note}"
                )
        elif result.claims and any(
            c.effective_status in ("unsupported", "contradicted", "failed") for c in result.claims
        ):
            lines.append("### Evaluated Claims / Parts With Insufficient Evidence")
            for c in result.claims:
                if c.effective_status in ("unsupported", "contradicted", "failed"):
                    lines.append(
                        f"- **{c.claim_id}** (`{c.sub_question_id}` | `{c.effective_status.upper()}` — not verified): {c.claim_text}"
                    )
        elif not result.sub_questions and not result.claims:
            lines.append(
                "- No usable evidence or sub-question findings were retrieved for this query."
            )
        else:
            lines.append(
                "- All sub-questions were answered with verified findings and no unsupported claims remain."
            )

        heuristic_note = (
            report.confidence_assessment.get("heuristic_disclaimer")
            if report is not None and report.confidence_assessment
            else None
        ) or (
            "Confidence scores reflect structured evidence heuristics (agreement, domain diversity, "
            "domain authority heuristic, recency, retrieval signal), not a probability of factual correctness."
        )
        lines.extend(
            [
                "",
                "## 5. Confidence and Limitations",
                f"- **Overall Heuristic Confidence:** `{overall_conf:.2f} ({overall_label})`",
            ]
        )
        if report is not None and report.confidence_assessment.get("assessment_text"):
            lines.append(f"- {report.confidence_assessment['assessment_text']}")
        lines.append(f"- **Heuristic Note:** {heuristic_note}")
        lines.append("- **Major Limitations Affecting This Answer:**")
        validation_errors = list(result.validation.get("errors", [])) if result.validation and not result.validation.get("is_valid", True) else []
        for err in validation_errors:
            lines.append(f"  - [Validation Error] {err}")
        if report is not None and report.limitations:
            validation_error_set = set(validation_errors)
            filtered_lims = [
                lim
                for lim in report.limitations
                if lim not in validation_error_set
                and "not factual truth probabilities" not in lim.lower()
                and "not probabilities of factual correctness" not in lim.lower()
            ]
            if filtered_lims:
                for lim in filtered_lims:
                    lines.append(f"  - {lim}")
            elif not validation_errors:
                lines.append("  - No additional major limitations recorded.")
        elif not validation_errors:
            lines.append("  - No additional major limitations recorded.")

        lines.extend(
            [
                "",
                "## 6. Executive Summary",
                (
                    report.executive_summary
                    if report is not None
                    else "Synthesis was not generated for this run."
                ),
                "",
                "## 7. Research Sub-Questions",
            ]
        )

        if report is not None and report.sub_question_reports:
            for sqr in report.sub_question_reports:
                sq_meta = subq_by_id.get(sqr.sub_question_id, {})
                queries_used = sq_meta.get("search_queries_used", [])
                lines.append(
                    f"- **{sqr.sub_question_id}** (`{sqr.overall_status}`, "
                    f"avg_confidence={sqr.average_confidence:.2f}): {sqr.question_text}"
                )
                if queries_used:
                    lines.append(f"  - Search queries: `{queries_used}`")
                lines.append(f"  - Summary: {sqr.summary}")
        elif result.sub_questions:
            for sq in result.sub_questions:
                lines.append(
                    f"- **{sq.get('sub_question_id')}**: {sq.get('question_text')} "
                    f"(queries=`{sq.get('search_queries_used', [])}`)"
                )
        else:
            lines.append("- No sub-questions recorded.")

        lines.extend(
            [
                "",
                "## 8. Sources Retrieved",
                f"- **Total Retrieved Sources:** {result.total_sources}",
                f"- **Independent Sources Retained:** {result.independent_sources_count} `{result.independent_source_ids}`",
            ]
        )
        if result.sources_metadata:
            for src in result.sources_metadata:
                sid = src.get("source_id", "UNKNOWN")
                title = src.get("title") or src.get("domain") or sid
                domain = src.get("domain") or "unknown"
                url = src.get("url") or ""
                pub_date = src.get("published_date") or "N/A"
                ind_flag = "independent" if src.get("is_independent") else "filtered_duplicate"
                sq_origin = src.get("sub_question_id") or "N/A"
                lines.append(
                    f"- **{sid}** [{ind_flag} | origin={sq_origin} | published={pub_date}]: "
                    f"{title} ({domain}) — {url}"
                )
        else:
            lines.append("- Detailed retrieved source metadata unavailable for this run.")

        lines.extend(["", "## 9. Extracted Claims"])
        if result.extracted_claims_metadata:
            for clm in result.extracted_claims_metadata:
                alt_sources = clm.get("alternate_source_ids") or []
                alt_note = f", merged_origins={alt_sources}" if alt_sources else ""
                lines.append(
                    f"- **{clm.get('claim_id')}** (`{clm.get('sub_question_id')}`, "
                    f"origin=`{clm.get('source_id')}`{alt_note}): {clm.get('claim_text')}"
                )
                if clm.get("exact_quote"):
                    lines.append(f'  - Extracted Origin Quote (ResearchAgent): "{clm.get("exact_quote")}"')
        elif result.claims:
            for c in result.claims:
                alt_note = (
                    f", merged_origins={c.alternate_origin_source_ids}"
                    if c.alternate_origin_source_ids
                    else ""
                )
                lines.append(
                    f"- **{c.claim_id}** (`{c.sub_question_id}`, origin=`{c.origin_source_id}`{alt_note}): {c.claim_text}"
                )
        else:
            lines.append("- No extracted claims available.")

        lines.extend(["", "## 10. Claim-by-Claim Verification Results"])
        if result.claims:
            for c in result.claims:
                lines.append(
                    f"- **{c.claim_id}** | Status: `{c.effective_status.upper()}` | "
                    f"Lifecycle State: `{c.final_state.value}` | Sub-Question: `{c.sub_question_id}` | "
                    f"Confidence: `{c.confidence.score:.2f} ({c.confidence.label})`"
                )
                lines.append(f"  - Claim: {c.claim_text}")
        else:
            lines.append("- No claims evaluated.")

        lines.extend(["", "## 11. Supporting and Contradicting Evidence"])
        if result.claims:
            for c in result.claims:
                lines.append(
                    f"- **{c.claim_id}** (`{c.effective_status}`): "
                    f"supporting=`{c.supporting_sources}`, contradicting=`{c.contradicting_sources}`, "
                    f"unrelated=`{c.unrelated_sources}`"
                )
                ext = extracted_by_id.get(c.claim_id, {})
                if ext.get("exact_quote"):
                    lines.append(
                        f'  - Extracted Claim Quote (`{ext.get("source_id", c.origin_source_id)}`, extraction provenance): '
                        f'"{ext.get("exact_quote")}"'
                    )
                verified_sup = [ev for ev in c.verified_evidence if ev.relation == "support"]
                verified_con = [ev for ev in c.verified_evidence if ev.relation == "contradict"]
                if verified_sup:
                    lines.append("  - Verified Supporting Evidence (ClaimVerifier):")
                    for ev in verified_sup:
                        quote_part = f' — Quote: "{ev.evidence_quote}"' if ev.evidence_quote else ""
                        reason_part = f" | Reasoning: {ev.reasoning}" if ev.reasoning else ""
                        lines.append(
                            f"    - `{ev.source_id}` (`{ev.verdict or 'SUPPORTED'}`, attempt={ev.attempt_number})"
                            f"{quote_part}{reason_part}"
                        )
                if verified_con:
                    lines.append("  - Verified Contradicting Evidence (ClaimVerifier):")
                    for ev in verified_con:
                        quote_part = f' — Quote: "{ev.evidence_quote}"' if ev.evidence_quote else ""
                        reason_part = f" | Reasoning: {ev.reasoning}" if ev.reasoning else ""
                        lines.append(
                            f"    - `{ev.source_id}` (`{ev.verdict or 'CONTRADICTED'}`, attempt={ev.attempt_number})"
                            f"{quote_part}{reason_part}"
                        )
                for err in c.evaluation_errors:
                    lines.append(
                        f"  - Evaluation Error (`{err.get('source_id')}`, attempt={err.get('attempt_number')}): "
                        f"{err.get('error')}"
                    )
        else:
            lines.append("- No claim-level evidence recorded.")

        lines.extend(["", "## 12. Source Citations and URLs"])
        if report is not None and report.source_citations:
            for cit in report.source_citations:
                src_meta = sources_by_id.get(cit.source_id, {})
                url = cit.url or src_meta.get("url", "")
                domain = cit.domain or src_meta.get("domain", "")
                title = cit.title or src_meta.get("title", "") or domain or cit.source_id
                lines.append(
                    f"- **{cit.source_id}**: {title} ({domain}) — {url} "
                    f"[cited_by={cit.cited_by_claims}]"
                )
        elif report is not None and report.cited_source_ids:
            for sid in report.cited_source_ids:
                src_meta = sources_by_id.get(sid, {})
                lines.append(
                    f"- **{sid}**: {src_meta.get('title', sid)} ({src_meta.get('domain', '')}) — "
                    f"{src_meta.get('url', '')}"
                )
        else:
            lines.append("- No supporting or contradicting source citations were established.")

        lines.extend(["", "## 13. Confidence Scores and Confidence Breakdown"])
        lines.append(f"- **Overall Heuristic Confidence:** `{overall_conf:.2f} ({overall_label})`")
        if report is not None and report.confidence_assessment:
            lines.append(f"- {report.confidence_assessment.get('assessment_text', '')}")
        if result.claims:
            for c in result.claims:
                b = c.confidence.breakdown
                lines.append(
                    f"- **{c.claim_id}**: score=`{c.confidence.score:.2f}` (`{c.confidence.label}`), "
                    f"basis=`{b.confidence_basis}`, agreement=`{b.source_agreement:.2f}`, "
                    f"diversity=`{b.independent_diversity:.2f}`, authority=`{b.source_authority_heuristic:.2f}`, "
                    f"recency=`{b.recency:.2f}`, retrieval=`{b.retrieval_signal:.2f}`, "
                    f"penalties=(contradiction={b.contradiction_penalty:.2f}, retry={b.retry_penalty:.2f}, "
                    f"error={b.error_penalty:.2f}), cap=`{b.applied_cap}`"
                )

        lines.extend(
            [
                "",
                "## 14. Orchestration and Retry Information",
                f"- **Total Dispatched Retries:** {summary.get('total_dispatched_retries', 0)}",
                f"- **Resolved on Retry:** {summary.get('resolved_on_retry', 0)}",
                f"- **Retry Exhausted Claims:** {summary.get('retry_exhausted', 0)}",
                f"- **State Transitions Logged:** {summary.get('transition_count', len(result.transition_log))}",
            ]
        )
        if result.unresolved_retry_queue:
            lines.append("- **Unresolved Retry Queue:**")
            for item in result.unresolved_retry_queue:
                lines.append(
                    f"  - `{item.get('claim_id')}` [{item.get('reason')} / {item.get('exhaustion_reason')}]: "
                    f"{item.get('description')}"
                )
        for c in result.claims:
            if c.retry_history:
                for rh in c.retry_history:
                    lines.append(
                        f"  - Retry `{c.claim_id}` attempt {rh.attempt_number} ({rh.reason.value}): "
                        f"outcome=`{rh.outcome.value}`, net_new={rh.net_new_independent_sources}, "
                        f"updated_status=`{rh.updated_effective_status}`"
                    )

        lines.extend(["", "## 15. Unresolved Claims and Unanswered Sub-Questions"])
        unanswered_ids = (
            report.overall_verification_outcome.get("unanswered_sub_question_ids", [])
            if report is not None and report.overall_verification_outcome
            else []
        )
        lines.append(f"- **Unanswered Sub-Questions:** `{unanswered_ids or 'None'}`")
        if report is not None and report.unresolved_claims:
            for u in report.unresolved_claims:
                lines.append(
                    f"- **{u.claim_id}** (`{u.sub_question_id}` | `{u.effective_status}` | "
                    f"`{u.confidence_score:.2f} {u.confidence_label}`): {u.claim_text} "
                    f"(reasons=`{u.reasons}`, errors={u.evaluation_error_count})"
                )
        else:
            lines.append("- **Unresolved Claims:** None")
        if report is not None and report.unresolved_conflicts:
            lines.append("- **Unresolved Conflict Details:**")
            for conflict in report.unresolved_conflicts:
                lines.append(f"  - {conflict}")

        lines.extend(
            [
                "",
                "## 16. Overall Verification Outcome",
                f"- **Pipeline Status:** `{result.status}`",
                f"- **Pipeline Completed:** `{summary.get('pipeline_completed', result.status == 'completed')}`",
                f"- **All Claims Terminal:** `{summary.get('all_claims_terminal', False)}`",
                f"- **All Claims Resolved:** `{summary.get('all_claims_resolved', False)}`",
                f"- **Resolution Status:** `{summary.get('resolution_status', 'unknown')}`",
                f"- **Verification Succeeded:** `{summary.get('verification_succeeded', False)}`",
                (
                    f"- **Claim Counts:** total={summary.get('total_claims', len(result.claims))}, "
                    f"supported={summary.get('supported', 0)}, "
                    f"partially_supported={summary.get('partially_supported', 0)}, "
                    f"contradicted={summary.get('contradicted', 0)}, "
                    f"unsupported={summary.get('unsupported', 0)}, "
                    f"failed={summary.get('failed', 0)}"
                ),
                f"- **Claims With Evaluation Errors:** {summary.get('claims_with_evaluation_errors', 0)} "
                f"(total errors={summary.get('total_evaluation_errors', 0)})",
                f"- **Unanswered Sub-Questions Count:** {summary.get('unanswered_sub_questions', len(unanswered_ids))}",
            ]
        )
        timings = summary.get("stage_timings_seconds")
        if isinstance(timings, dict) and timings:
            timing_bits = ", ".join(f"{k}={v:.2f}s" for k, v in timings.items() if isinstance(v, (int, float)))
            if timing_bits:
                lines.append(f"- **Stage Timings:** `{timing_bits}`")

        lines.extend(["", "## 17. Limitations and Final Conclusion", "### Models Actually Used"])
        if models_used:
            for key, val in models_used.items():
                lines.append(f"- **{key}:** `{val}`")
        else:
            lines.append(f"- **pipeline_mode:** `{result.mode}`")

        lines.extend(["", "### Evidence & System Limitations"])
        if result.validation and not result.validation.get("is_valid", True):
            for err in result.validation.get("errors", []):
                lines.append(f"- [Validation Error] {err}")
        if report is not None and report.limitations:
            for lim in report.limitations:
                lines.append(f"- {lim}")
        elif not result.validation or result.validation.get("is_valid", True):
            lines.append("- No additional limitations recorded.")

        if summary.get("verification_succeeded"):
            conclusion = (
                f"All {summary.get('total_claims', len(result.claims))} verified claim(s) across all "
                f"sub-questions resolved cleanly under strict quotation-grounded checks "
                f"(overall heuristic confidence {overall_conf:.2f} {overall_label})."
            )
        elif summary.get("pipeline_completed"):
            reasons_list: List[str] = []
            if summary.get("contradicted", 0) > 0:
                reasons_list.append(f"{summary['contradicted']} claim(s) contradicted")
            if summary.get("unsupported", 0) > 0:
                reasons_list.append(f"{summary['unsupported']} claim(s) unsupported")
            if summary.get("failed", 0) > 0:
                reasons_list.append(f"{summary['failed']} claim(s) failed verification")
            if summary.get("claims_with_evaluation_errors", 0) > 0:
                reasons_list.append(
                    f"{summary['claims_with_evaluation_errors']} claim(s) recorded "
                    f"{summary.get('total_evaluation_errors', 0)} source evaluation error(s)"
                )
            if summary.get("retry_exhausted", 0) > 0:
                reasons_list.append(f"{summary['retry_exhausted']} claim(s) exhausted retries")
            if summary.get("unanswered_sub_questions", 0) > 0:
                reasons_list.append(f"{summary['unanswered_sub_questions']} sub-question(s) received no claims")
            reason_clause = "; ".join(reasons_list) if reasons_list else "one or more claims remained incompletely resolved"
            conclusion = (
                f"The verification pipeline completed execution (`resolution_status={summary.get('resolution_status', 'completed_with_unresolved')}`), "
                f"but full verification did not succeed because {reason_clause}. "
                "Review Supporting and Contradicting Evidence (Section 11) and Unresolved Claims (Section 15) before relying on incomplete findings."
            )
        else:
            conclusion = (
                "The verification pipeline did not complete successfully (validation failed or no usable sources/claims were retrieved)."
            )

        lines.extend(["", "### Final Conclusion", conclusion])
        return "\n".join(lines) + "\n"

    @staticmethod
    def _write_pdf(markdown_text: str, pdf_path: Path) -> bool:
        """Render Markdown cleanly to PDF via markdown-it-py + PyMuPDF when available."""
        try:
            import pymupdf
            from markdown_it import MarkdownIt
        except ImportError:
            return False

        try:
            md_parser = MarkdownIt("commonmark", {"breaks": True}).enable("table")
            html_body = md_parser.render(markdown_text)
            html_doc = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<style>"
                "body { font-family: sans-serif; font-size: 10pt; line-height: 1.45; color: #111; }"
                "h1 { font-size: 16pt; margin-bottom: 8pt; border-bottom: 1px solid #ccc; padding-bottom: 4pt; }"
                "h2 { font-size: 12pt; margin-top: 12pt; margin-bottom: 4pt; color: #1f3a5f; }"
                "h3 { font-size: 10.5pt; margin-top: 8pt; margin-bottom: 3pt; }"
                "ul { margin-top: 3pt; margin-bottom: 6pt; padding-left: 16pt; }"
                "li { margin-bottom: 3pt; }"
                "code { font-family: monospace; font-size: 9pt; background: #f3f4f6; padding: 1pt 2pt; }"
                "</style></head><body>"
                f"{html_body}"
                "</body></html>"
            )
            story = pymupdf.Story(html=html_doc)
            mediabox = pymupdf.paper_rect("letter")
            content_rect = mediabox + (36, 36, -36, -36)

            def _rectfn(_rect_num: int, _filled: Any):
                return mediabox, content_rect, pymupdf.Identity

            writer = pymupdf.DocumentWriter(str(pdf_path))
            try:
                story.write(writer, _rectfn)
            finally:
                writer.close()
            return pdf_path.exists() and pdf_path.stat().st_size > 0
        except Exception:
            if pdf_path.exists():
                try:
                    pdf_path.unlink()
                except OSError:
                    pass
            return False

    @classmethod
    def export(
        cls,
        result: OrchestrationRunResult,
        *,
        report_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
        generate_pdf: bool = True,
    ) -> Dict[str, Any]:
        """Save Markdown, JSON, and optional PDF report into a unique run directory."""
        now = datetime.now(timezone.utc)
        resolved_run_id = run_id or cls.generate_run_id(now)
        generated_at = now.isoformat()
        root_dir = Path(report_dir) if report_dir is not None else cls.DEFAULT_REPORT_ROOT
        run_path = root_dir / resolved_run_id
        # Guarantee unique directory even if caller reuses timestamp
        while run_path.exists():
            resolved_run_id = cls.generate_run_id()
            run_path = root_dir / resolved_run_id
        run_path.mkdir(parents=True, exist_ok=False)

        markdown_text = cls.render_markdown(
            result,
            run_id=resolved_run_id,
            generated_at=generated_at,
        )
        md_path = run_path / "report.md"
        md_path.write_text(markdown_text, encoding="utf-8")

        json_payload: Dict[str, Any] = {
            "run_id": resolved_run_id,
            "generated_at": generated_at,
            **result.model_dump(mode="json"),
        }
        json_path = run_path / "report.json"
        json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

        pdf_created = False
        pdf_path = run_path / "report.pdf"
        if generate_pdf:
            pdf_created = cls._write_pdf(markdown_text, pdf_path)

        return {
            "run_id": resolved_run_id,
            "output_dir": str(run_path),
            "markdown_path": str(md_path),
            "json_path": str(json_path),
            "pdf_path": str(pdf_path) if pdf_created else None,
        }
