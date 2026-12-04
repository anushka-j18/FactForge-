from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    ResearchProvider,
    RetryRouter,
    TransitionLogger,
)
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
            r"CLAIM:\s*(.*?)\s*SOURCE EVIDENCE:\s*(.*)",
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
        self.similarity_threshold = similarity_threshold
        self.mode = mode

    DEFAULT_CUDA_MODEL = "Qwen/Qwen2.5-7B-Instruct"
    DEFAULT_CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

    @classmethod
    def resolve_default_model(cls, model_name: Optional[str] = None) -> str:
        if model_name:
            return model_name
        return cls.DEFAULT_CUDA_MODEL if torch.cuda.is_available() else cls.DEFAULT_CPU_MODEL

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
        )
        return orchestrator.run(
            research_input,
            synthesize=synthesize,
            reference_date=reference_date,
        )
