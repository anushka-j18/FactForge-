from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timezone
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from src.data.data_validator import ResearchDataValidator
from src.data.research_loader import ResearchDataLoader
from src.data.text_normalization import are_claims_semantically_equivalent, canonicalize_claim_signature, canonicalize_dates
from src.verification.claim_verifier import ClaimVerifier

from .confidence import ConfidenceScorer
from .research_provider import NullResearchProvider, ResearchProvider
from .retry_router import RetryRouter
from .schemas import (
    ClaimLifecycleState,
    ExhaustionReason,
    OrchestratedClaimResult,
    OrchestrationRunResult,
    RetryOutcome,
    RetryReason,
    RetryResult,
    StateTransitionRecord,
    SynthesizedReport,
    VerifiedEvidenceEntry,
)
from .state_machine import ClaimStateMachine, TransitionLogger
from .synthesizer import ReportSynthesizer


class FactForgeOrchestrator:
    """
    Central Track 3 orchestrator coordinating:
    1. ResearchDataLoader & ResearchDataValidator
    2. ClaimStateMachine & TransitionLogger
    3. ClaimVerifier (initial cross-check)
    4. RetryRouter (bounded retries via pluggable ResearchProvider)
    5. ConfidenceScorer (deterministic multi-parameter scoring)
    6. ReportSynthesizer (grounded Qwen or deterministic synthesis)
    """

    def __init__(
        self,
        data_loader: ResearchDataLoader,
        data_validator: ResearchDataValidator,
        claim_verifier: ClaimVerifier,
        state_machine: ClaimStateMachine,
        transition_logger: TransitionLogger,
        retry_router: RetryRouter,
        confidence_scorer: ConfidenceScorer,
        report_synthesizer: ReportSynthesizer,
        research_provider: Optional[ResearchProvider] = None,
        similarity_threshold: float = 0.90,
        mode: str = "orchestrated",
        max_sources_per_claim: Optional[int] = 4,
        min_source_relevance: float = 0.18,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.loader = data_loader
        self.validator = data_validator
        self.verifier = claim_verifier
        self.state_machine = state_machine
        self.logger = transition_logger
        self.retry_router = retry_router
        self.confidence_scorer = confidence_scorer
        self.synthesizer = report_synthesizer
        self.research_provider = (
            research_provider if research_provider is not None else retry_router.provider
        )
        self.similarity_threshold = similarity_threshold
        self.mode = mode
        self.max_sources_per_claim = max_sources_per_claim
        self.min_source_relevance = min_source_relevance
        self.progress_callback = progress_callback

    def _emit_progress(self, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(message)

    @staticmethod
    def _normalize_claim_key(claim_text: str, sub_question_id: str) -> Tuple[str, str]:
        sig = canonicalize_claim_signature(claim_text or "")
        if sig:
            return (str(sub_question_id or "").strip(), sig)
        cleaned = re.sub(r"[^\w\s]", "", (claim_text or "").lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return (str(sub_question_id or "").strip(), cleaned)

    @staticmethod
    def _merge_alternate_origin_sources(primary: Dict[str, Any], duplicate: Dict[str, Any]) -> None:
        primary_sid = str(primary.get("source_id", "")).strip()
        alt_list = primary.setdefault("alternate_source_ids", [])
        if not isinstance(alt_list, list):
            alt_list = []
            primary["alternate_source_ids"] = alt_list
        raw_alt = duplicate.get("alternate_source_ids", [])
        candidates = [duplicate.get("source_id"), *(raw_alt if isinstance(raw_alt, list) else [])]
        for candidate in candidates:
            clean_sid = str(candidate or "").strip()
            if clean_sid and clean_sid != primary_sid and clean_sid not in alt_list:
                alt_list.append(clean_sid)

    def _compute_claim_pair_similarities(
        self,
        claim_a: str,
        candidates: List[str],
    ) -> Optional[List[float]]:
        """Optionally compute cosine similarity via independence_filter encoder."""
        if not candidates:
            return None
        ind_filter = getattr(self.verifier, "independence_filter", None)
        encode_fn = getattr(ind_filter, "_encode_texts", None)
        if not callable(encode_fn):
            return None
        try:
            texts = [canonicalize_dates(claim_a), *[canonicalize_dates(c) for c in candidates]]
            embs = encode_fn(texts)
            sims = (embs[0:1] @ embs[1:].T).squeeze(0).tolist()
            if isinstance(sims, float):
                return [sims]
            return [float(s) for s in sims]
        except Exception:
            return None

    def _deduplicate_claims_within_subquestions(
        self,
        raw_claims: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merge duplicate or semantically equivalent claims within the same sub-question."""
        claims: List[Dict[str, Any]] = []
        claims_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
        claims_by_sq: Dict[str, List[Dict[str, Any]]] = {}

        for raw_claim in raw_claims:
            sq_id = str(raw_claim.get("sub_question_id", "")).strip()
            claim_text = str(raw_claim.get("claim_text", ""))
            key = self._normalize_claim_key(claim_text, sq_id)

            matched_primary: Optional[Dict[str, Any]] = None
            if key[1] and key in claims_by_key:
                matched_primary = claims_by_key[key]
            elif key[1] and sq_id in claims_by_sq:
                existing_in_sq = claims_by_sq[sq_id]
                sims = self._compute_claim_pair_similarities(
                    claim_text,
                    [str(c.get("claim_text", "")) for c in existing_in_sq],
                )
                for idx, candidate in enumerate(existing_in_sq):
                    sim_score = sims[idx] if sims is not None and idx < len(sims) else None
                    if are_claims_semantically_equivalent(
                        str(candidate.get("claim_text", "")),
                        claim_text,
                        similarity_score=sim_score,
                    ):
                        matched_primary = candidate
                        break

            if matched_primary is not None:
                self._merge_alternate_origin_sources(matched_primary, raw_claim)
                continue

            claim_entry = deepcopy(raw_claim)
            existing_alt = claim_entry.get("alternate_source_ids")
            if isinstance(existing_alt, list):
                claim_entry["alternate_source_ids"] = [str(s) for s in existing_alt if s]
            else:
                claim_entry["alternate_source_ids"] = []
            if key[1]:
                claims_by_key[key] = claim_entry
                claims_by_sq.setdefault(sq_id, []).append(claim_entry)
            claims.append(claim_entry)

        return claims

    def _record_transition(
        self,
        claim_id: str,
        to_state: ClaimLifecycleState,
        reason: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> StateTransitionRecord:
        if to_state == ClaimLifecycleState.PENDING:
            record = self.state_machine.initialize(
                claim_id=claim_id,
                reason=reason,
                metadata=metadata,
            )
        else:
            record = self.state_machine.transition(
                claim_id=claim_id,
                to_state=to_state,
                reason=reason,
                metadata=metadata,
            )

        if self.logger is not self.state_machine.logger:
            self.logger.record(
                claim_id=record.claim_id,
                from_state=record.from_state,
                to_state=record.to_state,
                reason=record.reason,
                attempt_number=record.attempt_number,
                metadata=record.metadata,
                timestamp=record.timestamp,
            )
        return record

    def _collect_transitions(self) -> List[StateTransitionRecord]:
        return self.logger.get_history()

    @staticmethod
    def _infer_exhaustion_reason(
        retry_history: List[RetryResult],
    ) -> Optional[ExhaustionReason]:
        if not retry_history:
            return None
        last_outcome = retry_history[-1].outcome
        if last_outcome == RetryOutcome.PROVIDER_ERROR:
            return ExhaustionReason.PROVIDER_ERROR
        if last_outcome == RetryOutcome.NO_USABLE_NEW_SOURCES:
            return ExhaustionReason.NO_USABLE_NEW_SOURCES
        return ExhaustionReason.UNRESOLVED_AFTER_NEW_EVIDENCE

    def _reconcile_retry_sources_for_claim(
        self,
        *,
        claim_id: str,
        claim_evidence: Dict[str, List[Any]],
        retry_history: List[RetryResult],
        source_metadata: Dict[str, Dict[str, Any]],
        canonical_source_by_url: Dict[str, str],
        independent_sources: List[Dict[str, Any]],
        independent_id_set: set[str],
    ) -> Dict[str, str]:
        """
        Canonicalize any retry-discovered URL already tracked in `source_metadata` so identical
        URLs never create duplicate citation/metadata records, and compute authoritative
        `is_independent` metadata for genuinely new retry sources.
        """
        alias_map: Dict[str, str] = {}

        for bucket in ("supporting_sources", "contradicting_sources", "unrelated_sources"):
            deduped_bucket: List[Dict[str, Any]] = []
            seen_bucket_ids: set[str] = set()
            for src in claim_evidence.get(bucket, []):
                if not isinstance(src, dict):
                    continue
                sid = str(src.get("source_id", "")).strip()
                if not sid:
                    continue

                target_sid = alias_map.get(sid, sid)
                if target_sid in source_metadata:
                    canon_src = deepcopy(source_metadata[target_sid])
                else:
                    norm_u = RetryRouter.normalize_url(str(src.get("url", "")))
                    if norm_u and norm_u in canonical_source_by_url:
                        target_sid = canonical_source_by_url[norm_u]
                        alias_map[sid] = target_sid
                        canon_src = deepcopy(source_metadata[target_sid])
                    else:
                        canon_src = deepcopy(src)
                        check_pool = list(independent_sources) + [canon_src]
                        checked = self.verifier.filter_independent_sources(
                            check_pool, threshold=self.similarity_threshold
                        )
                        is_indep = sid in {
                            str(item.get("source_id", "")) for item in checked
                        }
                        canon_src["is_independent"] = is_indep
                        source_metadata[sid] = canon_src
                        if norm_u:
                            canonical_source_by_url[norm_u] = sid
                        if is_indep:
                            independent_sources.append(deepcopy(canon_src))
                            independent_id_set.add(sid)
                        target_sid = sid

                if target_sid not in seen_bucket_ids:
                    seen_bucket_ids.add(target_sid)
                    deduped_bucket.append(canon_src)
            claim_evidence[bucket] = deduped_bucket

        if alias_map:
            for ev in claim_evidence.get("verified_evidence", []):
                if isinstance(ev, dict):
                    ev_sid = str(ev.get("source_id", "")).strip()
                    if ev_sid in alias_map:
                        ev["source_id"] = alias_map[ev_sid]

            for err in claim_evidence.get("evaluation_errors", []):
                if isinstance(err, dict):
                    err_sid = str(err.get("source_id", "") or "").strip()
                    if err_sid in alias_map:
                        err["source_id"] = alias_map[err_sid]

            for item in retry_history:
                for attr in (
                    "added_supporting_sources",
                    "added_contradicting_sources",
                    "added_unrelated_sources",
                ):
                    raw_list = getattr(item, attr, [])
                    remapped: List[str] = []
                    for s in raw_list:
                        mapped = alias_map.get(s, s)
                        if mapped not in remapped:
                            remapped.append(mapped)
                    setattr(item, attr, remapped)

        return alias_map

    def _rewrite_transition_source_aliases(
        self, claim_id: str, alias_map: Dict[str, str]
    ) -> None:
        """Keep transition_log source-ID metadata consistent with canonicalized retry source IDs."""
        seen_loggers = {id(self.logger): self.logger}
        sm_logger = getattr(self.state_machine, "logger", None)
        if sm_logger is not None:
            seen_loggers[id(sm_logger)] = sm_logger

        for lg in seen_loggers.values():
            for record in lg.get_history(claim_id=claim_id):
                meta = record.metadata
                if not isinstance(meta, dict):
                    continue
                for key in (
                    "net_new_source_ids",
                    "supporting_sources",
                    "contradicting_sources",
                    "unrelated_sources",
                ):
                    vals = meta.get(key)
                    if isinstance(vals, list):
                        new_vals: List[Any] = []
                        for v in vals:
                            mapped = alias_map.get(v, v) if isinstance(v, str) else v
                            if mapped not in new_vals:
                                new_vals.append(mapped)
                        meta[key] = new_vals

    @staticmethod
    def _build_resolution_summary(
        *,
        pipeline_completed: bool,
        claim_results: List[OrchestratedClaimResult],
        status_counts: Dict[str, int],
        retry_exhausted_count: int,
        sub_questions: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Compute execution vs. claim-resolution status flags for OrchestrationRunResult.summary."""
        has_claims = len(claim_results) > 0
        all_claims_terminal = has_claims and all(
            c.final_state in ClaimStateMachine.TERMINAL_STATES for c in claim_results
        )
        claims_with_evaluation_errors = sum(
            1 for c in claim_results if len(c.evaluation_errors) > 0
        )
        total_evaluation_errors = sum(
            len(c.evaluation_errors) for c in claim_results
        )

        claim_sub_q_ids = {c.sub_question_id for c in claim_results}
        declared_sub_q_ids = [
            str(sq.get("sub_question_id", "")).strip()
            for sq in (sub_questions or [])
            if isinstance(sq, dict) and str(sq.get("sub_question_id", "")).strip()
        ]
        unanswered_sub_questions = sum(
            1 for sq_id in declared_sub_q_ids if sq_id not in claim_sub_q_ids
        )

        all_claims_resolved = (
            pipeline_completed
            and has_claims
            and retry_exhausted_count == 0
            and claims_with_evaluation_errors == 0
            and unanswered_sub_questions == 0
            and all(
                c.effective_status in ("supported", "partially_supported")
                for c in claim_results
            )
        )
        has_unresolved_contradictions = status_counts.get("contradicted", 0) > 0
        has_exhausted_retries = retry_exhausted_count > 0

        if not pipeline_completed or not has_claims:
            resolution_status = "incomplete"
        elif all_claims_resolved:
            resolution_status = "resolved"
        else:
            resolution_status = "completed_with_unresolved"

        return {
            "pipeline_completed": pipeline_completed,
            "all_claims_terminal": all_claims_terminal,
            "all_claims_resolved": all_claims_resolved,
            "has_unresolved_contradictions": has_unresolved_contradictions,
            "has_exhausted_retries": has_exhausted_retries,
            "claims_with_evaluation_errors": claims_with_evaluation_errors,
            "total_evaluation_errors": total_evaluation_errors,
            "unanswered_sub_questions": unanswered_sub_questions,
            "resolution_status": resolution_status,
            "verification_succeeded": all_claims_resolved,
        }

    def run(
        self,
        research_input: str | Path | Dict[str, Any],
        *,
        synthesize: bool = True,
        reference_date: Optional[date | datetime] = None,
    ) -> OrchestrationRunResult:
        t_orch_start = time.perf_counter()
        if isinstance(reference_date, datetime):
            run_ref_date: date = reference_date.date()
        elif isinstance(reference_date, date):
            run_ref_date = reference_date
        else:
            run_ref_date = datetime.now(timezone.utc).date()

        # Step 1: Load and validate
        t_val_start = time.perf_counter()
        data = self.loader.load(research_input)
        validation = self.validator.validate(data)
        original_query = str(data.get("original_query", "")) if isinstance(data, dict) else ""

        if not validation["is_valid"]:
            raw_claims = data.get("extracted_claims", []) if isinstance(data, dict) else []
            if isinstance(raw_claims, list):
                seen_ids: set[str] = set()
                for idx, item in enumerate(raw_claims):
                    if not isinstance(item, dict):
                        continue
                    cid = item.get("claim_id")
                    if not isinstance(cid, str) or not cid.strip() or cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    self._record_transition(
                        claim_id=cid,
                        to_state=ClaimLifecycleState.PENDING,
                        reason="Claim registered prior to validation.",
                    )
                    self._record_transition(
                        claim_id=cid,
                        to_state=ClaimLifecycleState.VALIDATION_FAILED,
                        reason="Input research data failed ResearchDataValidator checks.",
                        metadata={"errors": validation.get("errors", [])},
                    )

            total_sources = (
                len(data.get("sources", []))
                if isinstance(data, dict) and isinstance(data.get("sources"), list)
                else 0
            )
            total_claims = len(raw_claims) if isinstance(raw_claims, list) else 0
            raw_sub_questions = (
                data.get("sub_questions", []) if isinstance(data, dict) else []
            )
            transitions = self._collect_transitions()
            return OrchestrationRunResult(
                status="validation_failed",
                mode=self.mode,
                original_query=original_query,
                validation=validation,
                total_sources=total_sources,
                independent_sources_count=0,
                independent_source_ids=[],
                claims=[],
                transition_log=transitions,
                unresolved_retry_queue=[],
                synthesized_report=None,
                summary={
                    "total_claims": total_claims,
                    "supported": 0,
                    "partially_supported": 0,
                    "contradicted": 0,
                    "unsupported": 0,
                    "failed": 0,
                    "resolved_on_retry": 0,
                    "retry_exhausted": 0,
                    "total_dispatched_retries": 0,
                    "unresolved_retry_count": 0,
                    "transition_count": len(transitions),
                    **self._build_resolution_summary(
                        pipeline_completed=False,
                        claim_results=[],
                        status_counts={},
                        retry_exhausted_count=0,
                        sub_questions=(
                            raw_sub_questions
                            if isinstance(raw_sub_questions, list)
                            else []
                        ),
                    ),
                },
            )

        sources: List[Dict[str, Any]] = data["sources"]
        raw_claims: List[Dict[str, Any]] = data["extracted_claims"]
        sub_questions: List[Dict[str, Any]] = data["sub_questions"]

        # Deduplicate equivalent claims within the same sub-question while preserving all origin source IDs
        claims = self._deduplicate_claims_within_subquestions(raw_claims)
        deduplicated_claims_count = len(raw_claims) - len(claims)

        subq_text_map = {
            str(sq["sub_question_id"]): str(sq.get("question_text", ""))
            for sq in sub_questions
        }
        source_metadata: Dict[str, Dict[str, Any]] = {
            str(src["source_id"]): deepcopy(src) for src in sources
        }

        initial_independent_sources = list(
            self.verifier.filter_independent_sources(
                sources, threshold=self.similarity_threshold
            )
        )
        independent_sources = list(initial_independent_sources)
        independent_id_set: set[str] = {
            str(s.get("source_id", "")) for s in initial_independent_sources if s.get("source_id")
        }
        for sid, meta in source_metadata.items():
            meta["is_independent"] = sid in independent_id_set

        # Canonical URL registry across the run (preferring independent sources per URL)
        canonical_source_by_url: Dict[str, str] = {}
        for sid, meta in source_metadata.items():
            norm_u = RetryRouter.normalize_url(str(meta.get("url", "")))
            if not norm_u:
                continue
            existing_canon = canonical_source_by_url.get(norm_u)
            if existing_canon is None or (
                sid in independent_id_set and existing_canon not in independent_id_set
            ):
                canonical_source_by_url[norm_u] = sid
        t_val_end = time.perf_counter()
        t_ver_start = t_val_end
        self._emit_progress(
            f"Validation & independence filter: {len(independent_sources)}/{len(sources)} "
            f"independent source(s), {len(claims)} unique claim(s)"
            + (f" ({deduplicated_claims_count} duplicate(s) skipped)" if deduplicated_claims_count else "")
        )

        # Step 2: Register claims with isolated per-claim evidence buckets
        per_claim_evidence: Dict[str, Dict[str, List[Any]]] = {}
        for claim in claims:
            cid = str(claim["claim_id"])
            self._record_transition(
                claim_id=cid,
                to_state=ClaimLifecycleState.PENDING,
                reason="Claim registered for orchestrated verification.",
                metadata={"sub_question_id": claim.get("sub_question_id")},
            )
            self._record_transition(
                claim_id=cid,
                to_state=ClaimLifecycleState.VALIDATED,
                reason="Research data validated by ResearchDataValidator.",
            )
            per_claim_evidence[cid] = {
                "supporting_sources": [],
                "contradicting_sources": [],
                "unrelated_sources": [],
                "verified_evidence": [],
                "evaluation_errors": [],
            }

        claim_results: List[OrchestratedClaimResult] = []
        unresolved_retry_queue: List[Dict[str, Any]] = []
        status_counts: Dict[str, int] = {
            "supported": 0,
            "partially_supported": 0,
            "contradicted": 0,
            "unsupported": 0,
            "failed": 0,
        }
        resolved_on_retry = 0
        retry_exhausted_count = 0
        total_dispatched_retries = 0

        total_claims_count = len(claims)
        for claim_idx, claim in enumerate(claims, 1):
            cid = str(claim["claim_id"])
            sub_q_id = str(claim["sub_question_id"])
            claim_evidence = per_claim_evidence[cid]
            verifier_raw_status: Optional[str] = None
            retry_history: List[RetryResult] = []
            exhaustion_reason: Optional[ExhaustionReason] = None
            effective_status: Literal[
                "supported", "partially_supported", "contradicted", "unsupported", "failed"
            ] = "unsupported"

            candidate_sources = list(initial_independent_sources)
            if (
                callable(getattr(self.verifier, "filter_relevant_sources", None))
                and self.max_sources_per_claim is not None
                and (
                    len(initial_independent_sources) > 3
                    or len(initial_independent_sources) > self.max_sources_per_claim
                )
            ):
                candidate_sources = self.verifier.filter_relevant_sources(
                    claim,
                    initial_independent_sources,
                    max_sources=self.max_sources_per_claim,
                    min_similarity=self.min_source_relevance,
                )

            # Step 3: Initial verification
            self._emit_progress(
                f"Verifying claim {claim_idx}/{total_claims_count} ({cid}) against "
                f"{len(candidate_sources)}/{len(initial_independent_sources)} relevant source(s)"
            )
            self._record_transition(
                claim_id=cid,
                to_state=ClaimLifecycleState.VERIFYING,
                reason=f"Verifying claim against {len(candidate_sources)} selected independent source(s).",
            )

            use_detailed_verifier = callable(getattr(self.verifier, "evaluate_entailment", None))
            fatal_failure = False
            claim_snapshot = deepcopy(claim)
            try:
                for src in candidate_sources:
                    src_copy = deepcopy(src)
                    verdict = ""
                    ev_quote = ""
                    reasoning = ""
                    try:
                        if use_detailed_verifier:
                            ev_res = self.verifier.evaluate_entailment(claim_snapshot, src_copy)
                            relation = ev_res["relation"]
                            verdict = str(ev_res.get("verdict", ""))
                            ev_quote = str(ev_res.get("evidence_quote", ""))
                            reasoning = str(ev_res.get("reasoning", ""))
                        else:
                            relation = self.verifier.check_entailment(claim_snapshot, src_copy)
                    except ValueError as exc:
                        relation = "unrelated"
                        claim_evidence["evaluation_errors"].append(
                            {
                                "source_id": src_copy.get("source_id"),
                                "attempt_number": 0,
                                "error": str(exc),
                            }
                        )
                    else:
                        claim_evidence["verified_evidence"].append(
                            {
                                "source_id": str(src_copy.get("source_id", "")),
                                "relation": relation,
                                "verdict": verdict,
                                "evidence_quote": ev_quote,
                                "reasoning": reasoning,
                                "attempt_number": 0,
                            }
                        )

                    if relation == "support":
                        claim_evidence["supporting_sources"].append(src_copy)
                    elif relation == "contradict":
                        claim_evidence["contradicting_sources"].append(src_copy)
                    else:
                        claim_evidence["unrelated_sources"].append(src_copy)
            except Exception as exc:
                fatal_failure = True
                effective_status = "failed"
                claim_evidence["evaluation_errors"].append(
                    {
                        "source_id": None,
                        "attempt_number": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                self._record_transition(
                    claim_id=cid,
                    to_state=ClaimLifecycleState.FAILED,
                    reason=f"Fatal verification exception: {type(exc).__name__}: {exc}",
                    metadata={"error": f"{type(exc).__name__}: {exc}"},
                )

            if not fatal_failure:
                cross_check = {
                    "supporting_sources": claim_evidence["supporting_sources"],
                    "contradicting_sources": claim_evidence["contradicting_sources"],
                    "unrelated_sources": claim_evidence["unrelated_sources"],
                    "independent_sources_count": len(initial_independent_sources),
                }
                verifier_raw_status = self.verifier.assign_verification_status(cross_check)
                effective_status = RetryRouter.compute_effective_status(
                    len(claim_evidence["supporting_sources"]),
                    len(claim_evidence["contradicting_sources"]),
                )

                if effective_status == "supported":
                    self._record_transition(
                        claim_id=cid,
                        to_state=ClaimLifecycleState.VERIFIED_SUPPORTED,
                        reason="Claim supported by >=2 independent sources with zero contradictions.",
                        metadata={
                            "supporting_sources": [
                                s.get("source_id") for s in claim_evidence["supporting_sources"]
                            ]
                        },
                    )
                elif effective_status == "partially_supported":
                    self._record_transition(
                        claim_id=cid,
                        to_state=ClaimLifecycleState.VERIFIED_PARTIAL,
                        reason="Claim supported by 1 independent source with zero contradictions.",
                        metadata={
                            "supporting_sources": [
                                s.get("source_id") for s in claim_evidence["supporting_sources"]
                            ]
                        },
                    )
                elif effective_status == "contradicted":
                    self._record_transition(
                        claim_id=cid,
                        to_state=ClaimLifecycleState.CONTRADICTION_DETECTED,
                        reason="Contradicting evidence detected during initial verification.",
                        metadata={
                            "verifier_raw_status": verifier_raw_status,
                            "supporting_sources": [
                                s.get("source_id") for s in claim_evidence["supporting_sources"]
                            ],
                            "contradicting_sources": [
                                s.get("source_id") for s in claim_evidence["contradicting_sources"]
                            ],
                        },
                    )
                else:
                    self._record_transition(
                        claim_id=cid,
                        to_state=ClaimLifecycleState.HALLUCINATION_DETECTED,
                        reason="No supporting or contradicting evidence found (potential hallucination).",
                        metadata={"verifier_raw_status": verifier_raw_status},
                    )

                # Step 4: Retry orchestration (only if contradicted or unsupported)
                current_state = self.state_machine.get_state(cid)
                if current_state in (
                    ClaimLifecycleState.CONTRADICTION_DETECTED,
                    ClaimLifecycleState.HALLUCINATION_DETECTED,
                ):
                    initial_reason = (
                        RetryReason.CONTRADICTION
                        if current_state == ClaimLifecycleState.CONTRADICTION_DETECTED
                        else RetryReason.HALLUCINATION
                    )
                    if self.retry_router.is_eligible(cid):
                        try:
                            retry_history = self.retry_router.run_retries(
                                claim=claim_snapshot,
                                current_evidence=claim_evidence,
                                reason=initial_reason,
                                original_query=original_query,
                                question_text=subq_text_map.get(sub_q_id, ""),
                            )
                        except Exception as exc:
                            fatal_failure = True
                            effective_status = "failed"
                            claim_evidence["evaluation_errors"].append(
                                {
                                    "source_id": None,
                                    "attempt_number": self.state_machine.get_dispatched_retries(cid),
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                    else:
                        # max_retries == 0: exhaust cleanly without dispatching
                        self._record_transition(
                            claim_id=cid,
                            to_state=ClaimLifecycleState.RETRY_EXHAUSTED,
                            reason="Retries disabled (max_retries=0) while claim remains unresolved.",
                            metadata={"max_retries": self.state_machine.max_retries},
                        )

                    # Canonicalize duplicate retry URLs and update authoritative independence metadata
                    alias_map = self._reconcile_retry_sources_for_claim(
                        claim_id=cid,
                        claim_evidence=claim_evidence,
                        retry_history=retry_history,
                        source_metadata=source_metadata,
                        canonical_source_by_url=canonical_source_by_url,
                        independent_sources=independent_sources,
                        independent_id_set=independent_id_set,
                    )
                    if alias_map:
                        self._rewrite_transition_source_aliases(cid, alias_map)

                    if not fatal_failure:
                        effective_status = RetryRouter.compute_effective_status(
                            len(claim_evidence["supporting_sources"]),
                            len(claim_evidence["contradicting_sources"]),
                        )

            final_state = self.state_machine.get_state(cid)
            dispatched_retries = self.state_machine.get_dispatched_retries(cid)
            total_dispatched_retries += dispatched_retries

            if dispatched_retries > 0 and final_state in (
                ClaimLifecycleState.VERIFIED_SUPPORTED,
                ClaimLifecycleState.VERIFIED_PARTIAL,
            ):
                resolved_on_retry += 1

            if final_state == ClaimLifecycleState.RETRY_EXHAUSTED:
                retry_exhausted_count += 1
                exhaustion_reason = self._infer_exhaustion_reason(retry_history)
                unresolved_retry_queue.append(
                    {
                        "claim_id": cid,
                        "reason": (
                            RetryReason.CONTRADICTION.value
                            if effective_status == "contradicted"
                            else RetryReason.HALLUCINATION.value
                        ),
                        "exhaustion_reason": (
                            exhaustion_reason.value if exhaustion_reason else None
                        ),
                        "dispatched_retries": dispatched_retries,
                        "supporting_sources": [
                            s.get("source_id") for s in claim_evidence["supporting_sources"]
                        ],
                        "contradicting_sources": [
                            s.get("source_id") for s in claim_evidence["contradicting_sources"]
                        ],
                        "description": (
                            f"Claim remained {effective_status} after {dispatched_retries} dispatched retry attempt(s)."
                        ),
                    }
                )

            status_counts[effective_status] = status_counts.get(effective_status, 0) + 1

            # Step 5: Confidence scoring
            confidence = self.confidence_scorer.score(
                claim=claim,
                evidence=claim_evidence,
                source_metadata=source_metadata,
                dispatched_retries=dispatched_retries,
                effective_status=effective_status,
                reference_date=run_ref_date,
            )

            claim_results.append(
                OrchestratedClaimResult(
                    claim_id=cid,
                    sub_question_id=sub_q_id,
                    claim_text=str(claim["claim_text"]),
                    origin_source_id=str(claim["source_id"]),
                    alternate_origin_source_ids=[
                        str(s) for s in claim.get("alternate_source_ids", []) if s
                    ],
                    final_state=final_state,
                    effective_status=effective_status,
                    verifier_raw_status=verifier_raw_status,
                    exhaustion_reason=exhaustion_reason,
                    supporting_sources=[
                        str(s["source_id"]) for s in claim_evidence["supporting_sources"]
                    ],
                    contradicting_sources=[
                        str(s["source_id"]) for s in claim_evidence["contradicting_sources"]
                    ],
                    unrelated_sources=[
                        str(s["source_id"]) for s in claim_evidence["unrelated_sources"]
                    ],
                    verified_evidence=[
                        VerifiedEvidenceEntry(**item)
                        for item in claim_evidence.get("verified_evidence", [])
                    ],
                    dispatched_retries=dispatched_retries,
                    retry_history=retry_history,
                    confidence=confidence,
                    evaluation_errors=list(claim_evidence["evaluation_errors"]),
                )
            )

        resolution_summary = self._build_resolution_summary(
            pipeline_completed=True,
            claim_results=claim_results,
            status_counts=status_counts,
            retry_exhausted_count=retry_exhausted_count,
            sub_questions=sub_questions,
        )
        t_ver_end = time.perf_counter()

        # Step 6: Report synthesis
        t_synth_start = t_ver_end
        synthesized_report: Optional[SynthesizedReport] = None
        if synthesize:
            self._emit_progress(f"Synthesizing verification report for {len(claim_results)} claim(s)...")
            synthesized_report = self.synthesizer.synthesize(
                original_query=original_query,
                sub_questions=sub_questions,
                claims=claim_results,
                sources=source_metadata,
                resolution_summary=resolution_summary,
            )
        t_synth_end = time.perf_counter()
        stage_timings_seconds = {
            "validation_and_filtering_seconds": round(t_val_end - t_val_start, 3),
            "verification_and_retries_seconds": round(t_ver_end - t_ver_start, 3),
            "synthesis_seconds": round(t_synth_end - t_synth_start, 3),
            "orchestration_total_seconds": round(t_synth_end - t_orch_start, 3),
        }
        self._emit_progress(
            "Stage timings (s): "
            f"validation_filter={stage_timings_seconds['validation_and_filtering_seconds']:.2f}s, "
            f"verification={stage_timings_seconds['verification_and_retries_seconds']:.2f}s, "
            f"synthesis={stage_timings_seconds['synthesis_seconds']:.2f}s"
        )

        transitions = self._collect_transitions()
        avg_conf = (
            round(sum(c.confidence.score for c in claim_results) / len(claim_results), 4)
            if claim_results
            else 0.0
        )
        overall_label = (
            synthesized_report.overall_confidence_label
            if synthesized_report is not None
            else ConfidenceScorer.label_for_score(
                avg_conf,
                effective_status="supported"
                if any(c.effective_status in ("supported", "partially_supported") for c in claim_results)
                else "unsupported",
                contradicting_count=0,
            )
        )

        for sid, meta in source_metadata.items():
            meta["is_independent"] = sid in independent_id_set

        sanitized_sources_meta = [
            {
                "source_id": str(src.get("source_id", "")),
                "url": str(src.get("url", "")),
                "domain": str(src.get("domain", "")),
                "title": str(src.get("title", "")),
                "published_date": src.get("published_date"),
                "fetched_at": src.get("fetched_at"),
                "sub_question_id": src.get("sub_question_id"),
                "is_independent": sid in independent_id_set,
            }
            for sid, src in source_metadata.items()
        ]
        sanitized_sub_questions = [
            {
                "sub_question_id": str(sq.get("sub_question_id", "")),
                "question_text": str(sq.get("question_text", "")),
                "search_queries_used": list(sq.get("search_queries_used", []))
                if isinstance(sq.get("search_queries_used"), list)
                else [],
            }
            for sq in sub_questions
            if isinstance(sq, dict)
        ]
        sanitized_extracted_claims = [
            {
                "claim_id": str(c.get("claim_id", "")),
                "sub_question_id": str(c.get("sub_question_id", "")),
                "source_id": str(c.get("source_id", "")),
                "alternate_source_ids": [
                    str(s) for s in c.get("alternate_source_ids", []) if s
                ],
                "claim_text": str(c.get("claim_text", "")),
                "exact_quote": str(c.get("exact_quote", "")),
                "confidence_at_retrieval": c.get("confidence_at_retrieval"),
            }
            for c in claims
            if isinstance(c, dict)
        ]

        # Step 7: Final result
        return OrchestrationRunResult(
            status="completed",
            mode=self.mode,
            original_query=original_query,
            validation=validation,
            total_sources=len(source_metadata),
            independent_sources_count=len(independent_sources),
            independent_source_ids=[str(s["source_id"]) for s in independent_sources],
            claims=claim_results,
            transition_log=transitions,
            unresolved_retry_queue=unresolved_retry_queue,
            synthesized_report=synthesized_report,
            sub_questions=sanitized_sub_questions,
            sources_metadata=sanitized_sources_meta,
            extracted_claims_metadata=sanitized_extracted_claims,
            summary={
                "total_claims": len(claims),
                "total_claims_before_dedup": len(raw_claims),
                "deduplicated_claims_count": deduplicated_claims_count,
                "verification_cache_hits": int(getattr(self.verifier, "cache_hits", 0)),
                **status_counts,
                "resolved_on_retry": resolved_on_retry,
                "retry_exhausted": retry_exhausted_count,
                "total_dispatched_retries": total_dispatched_retries,
                "unresolved_retry_count": len(unresolved_retry_queue),
                "transition_count": len(transitions),
                "overall_confidence": avg_conf,
                "overall_confidence_label": overall_label,
                "stage_timings_seconds": stage_timings_seconds,
                **resolution_summary,
            },
        )
