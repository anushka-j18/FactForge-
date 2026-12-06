from __future__ import annotations

import os
import re
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import torch

from src.data.data_validator import ResearchDataValidator
from src.data.research_loader import ResearchDataLoader
from src.models.qwen_model import QwenModel
from src.orchestration import (
    ClaimStateMachine,
    ConfidenceScorer,
    FactForgeOrchestrator,
    NullResearchProvider,
    OrchestrationRunResult,
    ReportSynthesizer,
    ResearchAgentProvider,
    ResearchProvider,
    RetryRouter,
    TransitionLogger,
)
from src.research_agent.agent import ResearchAgent
from src.research_agent.llm.mock_llm import MockLLMClient
from src.research_agent.mock_searcher import OfflineFixtureSearcher
from src.research_agent.search_engine import DuckDuckGoSearcher
from src.verification.claim_verifier import ClaimVerifier


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "and", "or",
    "as", "that", "this", "these", "those", "it", "its", "their", "while",
}


class MockQwenModel:
    """
    Lightweight offline entailment simulator for running and testing the
    FactForge pipeline without loading Qwen2.5-7B-Instruct.

    Results produced by this class are heuristic approximations, not real LLM inference.
    """

    @staticmethod
    def _extract_sections(user_prompt: str) -> Tuple[str, str]:
        claim_match = re.search(
            r"CLAIM:\s*(.*?)\s*(?:SOURCE TITLE[^\n]*:.*?\n\s*)?SOURCE EVIDENCE:\s*(.*)",
            user_prompt,
            flags=re.DOTALL,
        )
        if not claim_match:
            return "", user_prompt.strip()
        return claim_match.group(1).strip(), claim_match.group(2).strip()

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def _has_conflict(claim_text: str, evidence_sentence: str) -> bool:
        claim_low = claim_text.lower()
        ev_low = evidence_sentence.lower()

        negation_pairs = [
            ("without latency degradation", "latency penalties"),
            ("without latency degradation", "increases latency"),
            ("does not", "supports"),
            ("supports", "does not"),
            ("never", "always"),
        ]
        for left, right in negation_pairs:
            if left in claim_low and right in ev_low:
                return True

        claim_has_neg = bool(re.search(r"\b(not|no|never|without)\b", claim_low))
        ev_has_neg = bool(re.search(r"\b(not|no|never|without)\b", ev_low))
        return claim_has_neg != ev_has_neg

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        claim_text, evidence_text = self._extract_sections(user_prompt)
        claim_tokens = self._content_tokens(claim_text)
        sentences = self._split_sentences(evidence_text) or [evidence_text]

        best_sentence = ""
        best_ratio = 0.0
        for sentence in sentences:
            sent_tokens = self._content_tokens(sentence)
            if not claim_tokens or not sent_tokens:
                continue
            overlap = len(claim_tokens & sent_tokens) / len(claim_tokens)
            if overlap > best_ratio:
                best_ratio = overlap
                best_sentence = sentence

        if best_ratio < 0.25 or not best_sentence:
            return {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "reasoning": "[Mock] Source evidence does not sufficiently address the claim.",
                "evidence_quote": "",
            }

        if self._has_conflict(claim_text, best_sentence):
            return {
                "verdict": "CONTRADICTED",
                "reasoning": "[Mock] Source evidence contains conflicting statements against the claim.",
                "evidence_quote": best_sentence,
            }

        return {
            "verdict": "SUPPORTED",
            "reasoning": "[Mock] Source evidence aligns with key terms in the claim.",
            "evidence_quote": best_sentence,
        }


class FactForgePipeline:
    """
    End-to-end FactForge verification pipeline:
    1. Load research output (ResearchDataLoader)
    2. Validate schema and quote grounding (ResearchDataValidator)
    3. Filter independent sources and cross-check claims (ClaimVerifier)
    4. Collect conflicts and hallucination flags for retry queue
    """

    def __init__(
        self,
        qwen_model: Any,
        similarity_model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.90,
        mode: str = "qwen",
    ):
        self.loader = ResearchDataLoader()
        self.validator = ResearchDataValidator()
        self.verifier = ClaimVerifier(
            qwen_model=qwen_model,
            similarity_model_name=similarity_model_name,
        )
        self.similarity_model_name = similarity_model_name
        self.similarity_threshold = similarity_threshold
        self.mode = mode

    def _describe_models_used(
        self,
        *,
        result: Optional[OrchestrationRunResult] = None,
        research_llm: str = "pre-supplied input (no research agent executed)",
        search_engine: str = "pre-supplied input",
    ) -> Dict[str, Any]:
        is_mock_ver = self.mode == "mock" or isinstance(self.verifier.qwen, MockQwenModel)
        if is_mock_ver:
            ver_model = "MockQwenModel (offline-heuristic)"
        else:
            raw_name = str(getattr(self.verifier.qwen, "model_name", self.mode))
            qwen_device = getattr(self.verifier.qwen, "device", None)
            ver_model = f"{raw_name} [{qwen_device}]" if qwen_device else raw_name
        sim_model = str(
            getattr(
                self.verifier.independence_filter,
                "model_name",
                self.similarity_model_name,
            )
        )
        if result is not None and result.synthesized_report is not None:
            synth_mode = result.synthesized_report.synthesis_mode
            if synth_mode == "qwen":
                synth_model = f"{ver_model} (mode=qwen)"
            elif synth_mode == "deterministic_fallback":
                synth_model = f"deterministic_fallback (fallback from {ver_model})"
            else:
                synth_model = "mock (deterministic)"
        elif result is not None:
            synth_model = "disabled"
        else:
            synth_model = "not_executed"

        return {
            "research_llm": research_llm,
            "search_engine": search_engine,
            "verification_model": ver_model,
            "synthesis_model": synth_model,
            "similarity_model": sim_model,
        }

    DEFAULT_CUDA_MODEL = "Qwen/Qwen2.5-7B-Instruct"
    DEFAULT_MPS_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    DEFAULT_CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

    @staticmethod
    def _is_mps_available() -> bool:
        mps_backend = getattr(torch.backends, "mps", None)
        return mps_backend is not None and bool(mps_backend.is_available())

    @staticmethod
    def is_model_cached_locally(model_name: str) -> bool:
        """Check local HuggingFace hub cache on disk without issuing any network call."""
        hub_root = Path(
            os.environ.get(
                "HF_HUB_CACHE",
                os.path.join(
                    os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")),
                    "hub",
                ),
            )
        )
        model_dir = hub_root / f"models--{model_name.replace('/', '--')}"
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.is_dir():
            return False
        for snap in snapshots_dir.iterdir():
            if snap.is_dir() and (snap / "config.json").exists():
                return True
        return False

    @classmethod
    def resolve_default_model(cls, model_name: Optional[str] = None) -> str:
        if model_name:
            return model_name
        if torch.cuda.is_available():
            return cls.DEFAULT_CUDA_MODEL
        if cls._is_mps_available() and cls.is_model_cached_locally(cls.DEFAULT_MPS_MODEL):
            return cls.DEFAULT_MPS_MODEL
        return cls.DEFAULT_CPU_MODEL

    @classmethod
    def from_config(
        cls,
        model_name: Optional[str] = None,
        use_mock: bool = False,
        load_in_4bit: Optional[bool] = None,
        similarity_model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.90,
    ) -> "FactForgePipeline":
        if use_mock:
            qwen_model: Any = MockQwenModel()
            mode = "mock"
        else:
            resolved_model = cls.resolve_default_model(model_name)
            if load_in_4bit is None:
                load_in_4bit = torch.cuda.is_available()
            qwen_model = QwenModel(
                model_name=resolved_model,
                load_in_4bit=load_in_4bit,
            )
            mode = f"qwen ({resolved_model})"

        return cls(
            qwen_model=qwen_model,
            similarity_model_name=similarity_model_name,
            similarity_threshold=similarity_threshold,
            mode=mode,
        )

    def run(self, research_input: str | Path | Dict[str, Any]) -> Dict[str, Any]:
        data = self.loader.load(research_input)
        validation = self.validator.validate(data)

        if not validation["is_valid"]:
            return {
                "status": "validation_failed",
                "mode": self.mode,
                "original_query": data.get("original_query", ""),
                "validation": validation,
                "claims": [],
                "retry_queue": [],
                "summary": {
                    "total_claims": len(data.get("extracted_claims", [])),
                    "supported": 0,
                    "partially_supported": 0,
                    "contradicted": 0,
                    "unsupported": 0,
                    "retry_queue_count": 0,
                },
            }

        sources: List[Dict[str, Any]] = data["sources"]
        claims: List[Dict[str, Any]] = data["extracted_claims"]
        independent_sources = self.verifier.filter_independent_sources(
            sources, threshold=self.similarity_threshold
        )

        claim_reports: List[Dict[str, Any]] = []
        retry_queue: List[Dict[str, Any]] = []
        status_counts = {
            "supported": 0,
            "partially_supported": 0,
            "contradicted": 0,
            "unsupported": 0,
        }

        for claim in claims:
            supporting_sources: List[Dict[str, Any]] = []
            contradicting_sources: List[Dict[str, Any]] = []
            unrelated_sources: List[Dict[str, Any]] = []
            evaluation_errors: List[Dict[str, Any]] = []

            for src in independent_sources:
                try:
                    relation = self.verifier.check_entailment(claim, src)
                except ValueError as exc:
                    relation = "unrelated"
                    evaluation_errors.append(
                        {
                            "source_id": src.get("source_id"),
                            "error": str(exc),
                        }
                    )

                if relation == "support":
                    supporting_sources.append(src)
                elif relation == "contradict":
                    contradicting_sources.append(src)
                else:
                    unrelated_sources.append(src)

            cross_check = {
                "supporting_sources": supporting_sources,
                "contradicting_sources": contradicting_sources,
                "unrelated_sources": unrelated_sources,
                "independent_sources_count": len(independent_sources),
            }
            verification_status = self.verifier.assign_verification_status(cross_check)
            status_counts[verification_status] = status_counts.get(verification_status, 0) + 1

            conflict = self.verifier.detect_contradiction(claim, cross_check)
            is_hallucination = self.verifier.detect_hallucination(verification_status)

            if conflict is not None:
                retry_queue.append(conflict)
            elif is_hallucination:
                retry_queue.append(
                    {
                        "claim_id": claim.get("claim_id", "UNKNOWN"),
                        "reason": "hallucination",
                        "supporting_sources": [],
                        "contradicting_sources": [
                            s.get("source_id") for s in cross_check["contradicting_sources"]
                        ],
                        "description": "Claim was unsupported across all independent sources.",
                    }
                )

            claim_reports.append(
                {
                    "claim_id": claim.get("claim_id"),
                    "sub_question_id": claim.get("sub_question_id"),
                    "claim_text": claim.get("claim_text"),
                    "origin_source_id": claim.get("source_id"),
                    "verification_status": verification_status,
                    "supporting_sources": [
                        s.get("source_id") for s in cross_check["supporting_sources"]
                    ],
                    "contradicting_sources": [
                        s.get("source_id") for s in cross_check["contradicting_sources"]
                    ],
                    "unrelated_sources": [
                        s.get("source_id") for s in cross_check["unrelated_sources"]
                    ],
                    "contradiction_detected": conflict is not None,
                    "hallucination_detected": is_hallucination,
                    "evaluation_errors": evaluation_errors,
                }
            )

        return {
            "status": "completed",
            "mode": self.mode,
            "original_query": data.get("original_query", ""),
            "validation": validation,
            "total_sources": len(sources),
            "independent_sources_count": len(independent_sources),
            "independent_source_ids": [s.get("source_id") for s in independent_sources],
            "claims": claim_reports,
            "retry_queue": retry_queue,
            "summary": {
                "total_claims": len(claims),
                **status_counts,
                "retry_queue_count": len(retry_queue),
            },
        }

    def run_orchestrated(
        self,
        research_input: str | Path | Dict[str, Any],
        *,
        research_provider: Optional[ResearchProvider] = None,
        max_retries: int = 2,
        synthesize: bool = True,
        reference_date: Optional[date | datetime] = None,
        max_sources_per_claim: Optional[int] = 4,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> OrchestrationRunResult:
        """
        Execute the full Track 3 orchestrated pipeline (state machine, bounded
        retries, multi-parameter confidence scoring, and grounded synthesis)
        while leaving `run()` backward-compatible.
        """
        if not isinstance(max_retries, int) or max_retries < 0 or max_retries > 2:
            raise ValueError("max_retries must be an integer between 0 and 2.")

        provider = (
            research_provider if research_provider is not None else NullResearchProvider()
        )
        logger = TransitionLogger()
        state_machine = ClaimStateMachine(logger=logger, max_retries=max_retries)
        retry_router = RetryRouter(
            research_provider=provider,
            claim_verifier=self.verifier,
            data_validator=self.validator,
            state_machine=state_machine,
            transition_logger=logger,
            similarity_threshold=self.similarity_threshold,
            max_retries=max_retries,
        )
        confidence_scorer = ConfidenceScorer()
        use_mock = self.mode == "mock" or isinstance(self.verifier.qwen, MockQwenModel)
        synthesizer = ReportSynthesizer(
            qwen_model=None if use_mock else self.verifier.qwen,
            use_mock=use_mock,
        )

        orchestrator = FactForgeOrchestrator(
            data_loader=self.loader,
            data_validator=self.validator,
            claim_verifier=self.verifier,
            state_machine=state_machine,
            transition_logger=logger,
            retry_router=retry_router,
            confidence_scorer=confidence_scorer,
            report_synthesizer=synthesizer,
            research_provider=provider,
            similarity_threshold=self.similarity_threshold,
            mode=self.mode,
            max_sources_per_claim=max_sources_per_claim,
            progress_callback=progress_callback,
        )
        result = orchestrator.run(
            research_input,
            synthesize=synthesize,
            reference_date=reference_date,
        )
        models_used = self._describe_models_used(result=result)
        result.models_used = models_used
        result.summary["models_used"] = models_used
        return result

    def run_from_query(
        self,
        query: str,
        *,
        research_agent: Optional[ResearchAgent] = None,
        sources_per_sub_question: Optional[int] = None,
        max_retries: int = 2,
        synthesize: bool = True,
        reference_date: Optional[date | datetime] = None,
        use_mock: bool = False,
        require_live_research_llm: bool = False,
        max_claims_per_subquestion: Optional[int] = 5,
        max_sources_per_claim: Optional[int] = 4,
        search_retries: Optional[int] = 2,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> OrchestrationRunResult:
        """
        Execute the full end-to-end runtime path from a natural-language user query:
        ResearchAgent -> ResearchDataLoader/Validator -> ClaimVerifier ->
        FactForgeOrchestrator (with ResearchAgentProvider retries) -> Synthesis.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")
        if not isinstance(max_retries, int) or max_retries < 0 or max_retries > 2:
            raise ValueError("max_retries must be an integer between 0 and 2.")

        clean_query = query.strip()

        if use_mock:
            self.verifier.qwen = MockQwenModel()
            self.mode = "mock"

        is_mock_verification = self.mode == "mock" or isinstance(
            self.verifier.qwen, MockQwenModel
        )
        if research_agent is not None:
            agent = research_agent
        elif use_mock or is_mock_verification:
            agent = ResearchAgent(
                llm_client=MockLLMClient(),
                searcher=OfflineFixtureSearcher(),
                max_claims_per_subquestion=max_claims_per_subquestion,
            )
        else:
            agent = ResearchAgent(
                require_live_llm=require_live_research_llm,
                max_claims_per_subquestion=max_claims_per_subquestion,
                search_retries=search_retries,
            )

        is_mock_research = (
            isinstance(agent.llm, MockLLMClient)
            or type(agent.llm).__name__ == "MockLLMClient"
        )
        is_mock_search = isinstance(agent.searcher, OfflineFixtureSearcher)
        research_llm_name = str(
            getattr(agent, "llm_model_name", None)
            or getattr(agent.llm, "model", type(agent.llm).__name__)
        )
        research_mode_label = (
            "mock (MockLLMClient)"
            if is_mock_research
            else f"live ({type(agent.llm).__name__}:{research_llm_name})"
        )
        if is_mock_search:
            search_mode_label = "offline_fixture (OfflineFixtureSearcher)"
        elif type(agent.searcher) is DuckDuckGoSearcher:
            search_mode_label = "live (DuckDuckGoSearcher)"
        else:
            search_mode_label = f"custom ({type(agent.searcher).__name__})"
        verification_mode_label = "mock" if is_mock_verification else self.mode
        combined_mode = (
            self.mode
            if is_mock_research == is_mock_verification
            else f"{verification_mode_label} | research:{research_mode_label}"
        )

        if progress_callback is not None:
            progress_callback(f"Researching query via {research_mode_label} & {search_mode_label}...")
        t_research_start = time.perf_counter()
        try:
            research_output = agent.run(
                clean_query,
                sources_per_sub_question=sources_per_sub_question,
            )
        except (httpx.HTTPError, OSError, TimeoutError, ConnectionError, RuntimeError) as exc:
            err_msg = f"Research retrieval failed ({type(exc).__name__}): {exc}"
            return OrchestrationRunResult(
                status="validation_failed",
                mode=combined_mode,
                original_query=clean_query,
                validation={
                    "is_valid": False,
                    "errors": [err_msg],
                    "warnings": [],
                    "summary": {
                        "total_sources": 0,
                        "total_claims": 0,
                        "total_sub_questions": 0,
                        "total_errors": 1,
                        "total_warnings": 0,
                    },
                },
                total_sources=0,
                independent_sources_count=0,
                independent_source_ids=[],
                claims=[],
                transition_log=[],
                unresolved_retry_queue=[],
                synthesized_report=None,
                summary={
                    "total_claims": 0,
                    "supported": 0,
                    "partially_supported": 0,
                    "contradicted": 0,
                    "unsupported": 0,
                    "failed": 0,
                    "resolved_on_retry": 0,
                    "retry_exhausted": 0,
                    "total_dispatched_retries": 0,
                    "unresolved_retry_count": 0,
                    "transition_count": 0,
                    "empty_retrieval": True,
                    "pipeline_completed": False,
                    "all_claims_terminal": False,
                    "all_claims_resolved": False,
                    "has_unresolved_contradictions": False,
                    "has_exhausted_retries": False,
                    "claims_with_evaluation_errors": 0,
                    "total_evaluation_errors": 0,
                    "unanswered_sub_questions": 0,
                    "resolution_status": "incomplete",
                    "verification_succeeded": False,
                    "research_error": err_msg,
                    "research_mode": research_mode_label,
                    "search_mode": search_mode_label,
                    "verification_mode": verification_mode_label,
                    "is_mock_research": is_mock_research,
                    "is_mock_search": is_mock_search,
                    "is_mock_verification": is_mock_verification,
                },
            )

        t_research_seconds = round(time.perf_counter() - t_research_start, 3)

        provider = ResearchAgentProvider(research_agent=agent)
        result = self.run_orchestrated(
            research_output,
            research_provider=provider,
            max_retries=max_retries,
            synthesize=synthesize,
            reference_date=reference_date,
            max_sources_per_claim=max_sources_per_claim,
            progress_callback=progress_callback,
        )

        timings = dict(result.summary.get("stage_timings_seconds", {}))
        timings["research_seconds"] = t_research_seconds
        timings["end_to_end_total_seconds"] = round(
            t_research_seconds + float(timings.get("orchestration_total_seconds", 0.0)),
            3,
        )
        result.summary["stage_timings_seconds"] = timings

        result.mode = combined_mode
        models_used = self._describe_models_used(
            result=result,
            research_llm=research_mode_label,
            search_engine=search_mode_label,
        )
        result.models_used = models_used
        result.summary["models_used"] = models_used
        result.summary["research_mode"] = research_mode_label
        result.summary["search_mode"] = search_mode_label
        result.summary["verification_mode"] = verification_mode_label
        result.summary["is_mock_research"] = is_mock_research
        result.summary["is_mock_search"] = is_mock_search
        result.summary["is_mock_verification"] = is_mock_verification

        research_meta = research_output.metadata if isinstance(research_output.metadata, dict) else {}
        decomp_fallback = bool(research_meta.get("decomposition_fallback_used", False))
        decomp_err = research_meta.get("decomposition_error")
        ext_errors = list(research_meta.get("extraction_errors", []) or [])
        search_errors = list(research_meta.get("search_errors", []) or [])
        search_events = list(research_meta.get("search_events", []) or [])
        result.summary["research_decomposition_fallback_used"] = decomp_fallback
        result.summary["research_decomposition_error"] = decomp_err
        result.summary["research_extraction_error_count"] = len(ext_errors)
        result.summary["research_extraction_errors"] = ext_errors
        result.summary["search_error_count"] = len(search_errors)
        result.summary["search_errors"] = search_errors
        result.summary["search_events"] = search_events

        empty_retrieval = (
            len(research_output.sources) == 0
            or len(research_output.extracted_claims) == 0
        )
        if empty_retrieval:
            empty_msg = (
                "Empty research retrieval: ResearchAgent returned "
                f"{len(research_output.sources)} source(s) and "
                f"{len(research_output.extracted_claims)} extracted claim(s); "
                "verification could not succeed."
            )
            result.status = "validation_failed"
            result.validation["is_valid"] = False
            errors = list(result.validation.get("errors", []))
            warnings = list(result.validation.get("warnings", []))
            if empty_msg not in errors:
                errors.append(empty_msg)
            if empty_msg not in warnings:
                warnings.append(empty_msg)
            result.validation["errors"] = errors
            result.validation["warnings"] = warnings
            val_summary = dict(result.validation.get("summary", {}))
            val_summary["total_errors"] = len(errors)
            val_summary["total_warnings"] = len(warnings)
            result.validation["summary"] = val_summary
            result.summary["empty_retrieval"] = True
            result.summary["pipeline_completed"] = False
            result.summary["all_claims_terminal"] = False
            result.summary["all_claims_resolved"] = False
            result.summary["has_unresolved_contradictions"] = False
            result.summary["has_exhausted_retries"] = False
            result.summary["resolution_status"] = "incomplete"
            result.summary["verification_succeeded"] = False

            if result.synthesized_report is not None:
                result.synthesized_report.executive_summary = (
                    f"Verification incomplete for '{clean_query}': "
                    "ResearchAgent returned no usable sources or claims."
                )
                if empty_msg not in result.synthesized_report.limitations:
                    result.synthesized_report.limitations.append(empty_msg)
        else:
            result.summary["empty_retrieval"] = False
            if result.status != "completed":
                result.summary["pipeline_completed"] = False
                result.summary["all_claims_resolved"] = False
                result.summary["resolution_status"] = "incomplete"
                result.summary["verification_succeeded"] = False
            else:
                result.summary["verification_succeeded"] = bool(
                    result.summary.get("all_claims_resolved", False)
                )

        if (
            is_mock_research
            and result.synthesized_report is not None
            and not is_mock_verification
        ):
            mock_note = (
                "ResearchAgent executed in mock mode (MockLLMClient); "
                "decomposition and claim extraction did not use a live LLM."
            )
            if mock_note not in result.synthesized_report.limitations:
                result.synthesized_report.limitations.append(mock_note)

        if result.synthesized_report is not None:
            if decomp_fallback:
                decomp_note = (
                    f"Research query decomposition fell back to original question: {decomp_err or 'LLM error'}."
                )
                if decomp_note not in result.synthesized_report.limitations:
                    result.synthesized_report.limitations.append(decomp_note)
            if ext_errors:
                ext_note = (
                    f"Research claim extraction encountered {len(ext_errors)} LLM error(s) across retrieved sources."
                )
                if ext_note not in result.synthesized_report.limitations:
                    result.synthesized_report.limitations.append(ext_note)
            for s_err in search_errors:
                if isinstance(s_err, dict):
                    sq_ref = s_err.get("sub_question_id", "UNKNOWN")
                    st = s_err.get("status", "provider_error")
                    detail = s_err.get("error", "")
                    s_note = f"Search retrieval failed for {sq_ref} ({st}): {detail}"
                    if s_note not in result.synthesized_report.limitations:
                        result.synthesized_report.limitations.append(s_note)
            ReportSynthesizer.synchronize_report_state(
                result.synthesized_report,
                summary=result.summary,
            )

        return result
