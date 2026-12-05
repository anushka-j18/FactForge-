"""Main FactForge Research & Source Retrieval Agent (Member 1 - Jhalak Verma).

Provides the unified, high-level interface for the entire research track:
- Question decomposition
- Multi-source search & scraping
- Atomic claim extraction with verbatim grounding
- Self-correction re-research handling

Usage:
    from src.research_agent import ResearchAgent

    agent = ResearchAgent()
    output = agent.run("Is PostgreSQL or MongoDB better for a scalable SaaS application?")
"""

from __future__ import annotations
import asyncio
import inspect
import logging
import re
from typing import Any, Dict, List, Literal, Optional
from datetime import datetime, timezone

from src.data.text_normalization import are_claims_semantically_equivalent, canonicalize_claim_signature
from .schemas import Claim, Source, SubQuestion, ResearchAgentOutput
from .query_decomposer import QueryDecomposer, decompose_question
from .search_engine import DuckDuckGoSearcher, normalize_url, search_sources
from .claim_extractor import ClaimExtractor, extract_claims
from .re_research_handler import ReResearchHandler
from .llm.base import BaseLLMClient
from .llm.local_ollama import OllamaClient
from .llm.mock_llm import MockLLMClient

logger = logging.getLogger(__name__)


class ResearchAgent:
    """The master coordinator for Member 1 (Research & Retrieval Track)."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        searcher: Optional[DuckDuckGoSearcher] = None,
        extractor: Optional[ClaimExtractor] = None,
        decomposer: Optional[QueryDecomposer] = None,
        default_sources_per_sq: int = 2,
        require_live_llm: bool = False,
        max_claims_per_subquestion: Optional[int] = 5,
        search_retries: Optional[int] = None,
    ):
        # Resolve LLM client (Ollama with explicit error if live LLM is required)
        self.llm_status_reason: Optional[str] = None
        if llm_client is not None:
            self.llm = llm_client
        else:
            ollama = OllamaClient()
            ready, reason = ollama.validate_ready()
            if ready:
                self.llm = ollama
                self.llm_status_reason = reason
            elif require_live_llm:
                raise RuntimeError(
                    f"Live ResearchAgent cannot run without Ollama: {reason} "
                    "Use --mock for offline heuristic execution."
                )
            else:
                logger.warning(f"Ollama unavailable ({reason}); using MockLLMClient fallback.")
                self.llm = MockLLMClient()
                self.llm_status_reason = reason

        if isinstance(self.llm, OllamaClient):
            self.llm_model_name = self.llm._resolve_model()
        elif isinstance(self.llm, MockLLMClient) or type(self.llm).__name__ == "MockLLMClient":
            self.llm_model_name = "mock-llm"
        else:
            self.llm_model_name = str(getattr(self.llm, "model", type(self.llm).__name__))

        if searcher is not None:
            self.searcher = searcher
        elif search_retries is not None:
            self.searcher = DuckDuckGoSearcher(search_retries=search_retries)
        else:
            self.searcher = DuckDuckGoSearcher()
        self.extractor = extractor or ClaimExtractor(llm_client=self.llm)
        self.decomposer = decomposer or QueryDecomposer(llm_client=self.llm)
        self.re_research_handler = ReResearchHandler(
            searcher=self.searcher,
            extractor=self.extractor,
            llm_client=self.llm
        )
        self.default_sources_per_sq = default_sources_per_sq
        self.max_claims_per_subquestion = max_claims_per_subquestion
        self._last_original_query: str = ""

    @staticmethod
    def _normalize_claim_key(claim_text: str, sub_question_id: str) -> tuple[str, str]:
        sig = canonicalize_claim_signature(claim_text or "")
        if sig:
            return (sub_question_id, sig)
        normalized = re.sub(r"[^\w\s]", "", (claim_text or "").lower())
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return (sub_question_id, normalized)

    @staticmethod
    def _merge_origin_source_id(existing: Claim, duplicate: Claim) -> None:
        candidates = [duplicate.source_id, *(duplicate.alternate_source_ids or [])]
        for sid in candidates:
            clean_sid = str(sid or "").strip()
            if (
                clean_sid
                and clean_sid != existing.source_id
                and clean_sid not in existing.alternate_source_ids
            ):
                existing.alternate_source_ids.append(clean_sid)

    def run(self, question: str, sources_per_sub_question: Optional[int] = None) -> ResearchAgentOutput:
        """Executes the full research pipeline across all sub-questions synchronously."""
        n_sources = sources_per_sub_question or self.default_sources_per_sq
        self._last_original_query = question
        logger.info(f"Starting FactForge Research Pipeline for query: '{question}' (sources/sq: {n_sources})")

        # 1. Query Decomposition
        raw_sub_questions = self.decomposer.decompose(question)
        total_sq = len(raw_sub_questions)
        logger.info(f"Decomposed query into {total_sq} sub-questions.")

        sub_question_models: List[SubQuestion] = []
        all_sources: List[Source] = []
        all_claims: List[Claim] = []

        sources_by_url: dict[str, Source] = {}
        seen_claims_by_sq: dict[str, List[Claim]] = {}
        seen_claim_keys: dict[tuple[str, str], Claim] = {}
        extraction_errors: List[Dict[str, str]] = []
        search_errors: List[Dict[str, Any]] = []
        search_events: List[Dict[str, Any]] = []
        source_counter = 1
        claim_counter = 1

        decomp_error = getattr(self.decomposer, "last_error", None)
        decomp_fallback = bool(getattr(self.decomposer, "last_used_fallback", False))

        for i, sq_text in enumerate(raw_sub_questions, 1):
            sq_id = f"SUB-{i:03d}"
            cleaned_query = self.searcher.clean_search_query(sq_text)

            sub_q_obj = SubQuestion(
                sub_question_id=sq_id,
                question_text=sq_text,
                search_queries_used=[cleaned_query]
            )
            sub_question_models.append(sub_q_obj)

            # 2. Search & Scrape sources for this sub-question
            logger.info(f"[Research {i}/{total_sq}] Retrieving sources for {sq_id}: '{sq_text}'")
            events_before = len(getattr(self.searcher, "search_events", []) or [])
            sources = self.searcher.search_and_scrape(
                sub_question=sq_text,
                n=n_sources,
                start_index=source_counter
            )
            searcher_events = getattr(self.searcher, "search_events", None)
            if isinstance(searcher_events, list) and len(searcher_events) > events_before:
                for ev in searcher_events[events_before:]:
                    ev_copy = dict(ev)
                    ev_copy.setdefault("sub_question_id", sq_id)
                    search_events.append(ev_copy)
            search_status = getattr(self.searcher, "last_search_status", "idle")
            search_err = getattr(self.searcher, "last_search_error", None)
            if not sources and search_status in (
                "connection_error",
                "rate_limited",
                "timeout",
                "provider_error",
                "unavailable",
            ):
                search_errors.append(
                    {
                        "sub_question_id": sq_id,
                        "query": cleaned_query,
                        "status": search_status,
                        "error": str(search_err or search_status),
                    }
                )

            sq_seen_urls: set[str] = set()
            sq_claim_count = 0
            for src in sources:
                url_key = normalize_url(src.url) or (src.url or "").strip()
                if not url_key or url_key in sq_seen_urls:
                    continue
                sq_seen_urls.add(url_key)

                if url_key in sources_by_url:
                    # Reuse already-scraped Source without duplicating Source records
                    # or mutating its original sub_question_id / source_id provenance.
                    target_source = sources_by_url[url_key]
                else:
                    src.source_id = f"SRC-{source_counter:03d}"
                    if not src.sub_question_id:
                        src.sub_question_id = sq_id
                    sources_by_url[url_key] = src
                    all_sources.append(src)
                    source_counter += 1
                    target_source = src

                if (
                    self.max_claims_per_subquestion is not None
                    and sq_claim_count >= self.max_claims_per_subquestion
                ):
                    continue

                remaining = (
                    self.max_claims_per_subquestion - sq_claim_count
                    if self.max_claims_per_subquestion is not None
                    else None
                )

                # 3. Extract atomic claims from each relevant source for this sub-question
                extract_kwargs: Dict[str, object] = {
                    "source": target_source,
                    "sub_question": sq_text,
                    "sub_question_id": sq_id,
                    "claim_start_idx": claim_counter,
                }
                if remaining is not None:
                    try:
                        if "max_claims" in inspect.signature(self.extractor.extract).parameters:
                            extract_kwargs["max_claims"] = remaining
                    except (TypeError, ValueError):
                        pass

                claims = self.extractor.extract(**extract_kwargs)
                ext_err = getattr(self.extractor, "last_error", None)
                if ext_err:
                    extraction_errors.append(
                        {
                            "source_id": target_source.source_id,
                            "sub_question_id": sq_id,
                            "error": str(ext_err),
                        }
                    )

                for c in claims:
                    if (
                        self.max_claims_per_subquestion is not None
                        and sq_claim_count >= self.max_claims_per_subquestion
                    ):
                        break
                    claim_key = self._normalize_claim_key(c.claim_text, sq_id)
                    if not claim_key[1]:
                        continue
                    existing_match = seen_claim_keys.get(claim_key)
                    if existing_match is None:
                        for candidate in seen_claims_by_sq.get(sq_id, []):
                            if are_claims_semantically_equivalent(candidate.claim_text, c.claim_text):
                                existing_match = candidate
                                break
                    if existing_match is not None:
                        self._merge_origin_source_id(existing_match, c)
                        continue
                    seen_claim_keys[claim_key] = c
                    seen_claims_by_sq.setdefault(sq_id, []).append(c)
                    c.claim_id = f"CLM-{claim_counter:03d}"
                    all_claims.append(c)
                    claim_counter += 1
                    sq_claim_count += 1
                    # Register claim in re-research handler memory
                    self.re_research_handler.register_claim(c, sq_text)

        self.re_research_handler.sync_counters(source_counter, claim_counter)

        output = ResearchAgentOutput(
            original_query=question,
            attempt_number=1,
            is_re_research=False,
            sub_questions=sub_question_models,
            sources=all_sources,
            extracted_claims=all_claims,
            metadata={
                "total_sub_questions": len(sub_question_models),
                "total_sources": len(all_sources),
                "total_claims": len(all_claims),
                "llm_client": type(self.llm).__name__,
                "llm_model": self.llm_model_name,
                "is_mock_llm": isinstance(self.llm, MockLLMClient)
                or type(self.llm).__name__ == "MockLLMClient",
                "llm_status_reason": getattr(self, "llm_status_reason", None),
                "decomposition_fallback_used": decomp_fallback,
                "decomposition_error": decomp_error,
                "extraction_error_count": len(extraction_errors),
                "extraction_errors": extraction_errors,
                "search_error_count": len(search_errors),
                "search_errors": search_errors,
                "search_events": search_events,
                "engine": "FactForge ResearchAgent (Local AI + DuckDuckGo)",
                "generated_at": datetime.now(timezone.utc).isoformat()
            }
        )

        logger.info(
            f"Research Pipeline completed: {len(all_sources)} sources, {len(all_claims)} claims extracted."
        )
        return output

    async def arun(self, question: str, sources_per_sub_question: Optional[int] = None) -> ResearchAgentOutput:
        """Asynchronous wrapper for non-blocking execution inside FastAPI or LangGraph."""
        return await asyncio.to_thread(self.run, question, sources_per_sub_question)

    def re_research(
        self,
        claim_id: str,
        reason: Literal["contradiction", "hallucination"],
        claim: Optional[Claim] = None,
        sub_question: Optional[str] = None
    ) -> List[Claim]:
        """Exposes the 1.4 / 1.5 deliverable returning extracted retry claims."""
        return self.re_research_handler.re_research(
            claim_id=claim_id,
            reason=reason,
            claim=claim,
            sub_question=sub_question
        )

    def re_research_output(
        self,
        claim_id: str,
        reason: Literal["contradiction", "hallucination"],
        claim: Optional[Claim] = None,
        sub_question: Optional[str] = None,
        original_query: Optional[str] = None,
        exclude_urls: Optional[List[str]] = None,
    ) -> ResearchAgentOutput:
        """Executes self-correction retry and returns a complete ResearchAgentOutput with Sources and Claims.

        Intended for Track 3 (Anushka) and Track 2 (Sanjana) so retry verification receives both
        the newly scraped Source records (raw_text) and the extracted Claim records.
        """
        re_kwargs: Dict[str, Any] = {
            "claim_id": claim_id,
            "reason": reason,
            "claim": claim,
            "sub_question": sub_question,
        }
        try:
            sig = inspect.signature(self.re_research_handler.re_research_with_sources)
            if "exclude_urls" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                re_kwargs["exclude_urls"] = exclude_urls
        except (TypeError, ValueError):
            pass

        sources, claims, query_used, resolved_sq, attempt_num, cap_reached = (
            self.re_research_handler.re_research_with_sources(**re_kwargs)
        )

        target_sq_id = "SUB-001"
        if claim is not None:
            target_sq_id = claim.sub_question_id
        elif claim_id in self.re_research_handler.claim_registry:
            target_sq_id = self.re_research_handler.claim_registry[claim_id][0].sub_question_id

        sub_questions = [
            SubQuestion(
                sub_question_id=target_sq_id,
                question_text=resolved_sq or (claim.claim_text if claim else claim_id),
                search_queries_used=[query_used] if query_used else []
            )
        ]

        return ResearchAgentOutput(
            original_query=original_query or self._last_original_query or resolved_sq or claim_id,
            attempt_number=attempt_num + 1,
            is_re_research=True,
            sub_questions=sub_questions,
            sources=sources,
            extracted_claims=claims,
            metadata={
                "target_claim_id": claim_id,
                "reason": reason,
                "retry_cap_reached": cap_reached,
                "total_sub_questions": len(sub_questions),
                "total_sources": len(sources),
                "total_claims": len(claims),
                "duplicate_urls_filtered": int(
                    getattr(self.re_research_handler, "last_duplicate_urls_filtered", 0) or 0
                ),
                "engine": "FactForge ResearchAgent (Re-Research)",
                "generated_at": datetime.now(timezone.utc).isoformat()
            }
        )

    async def are_research_output(
        self,
        claim_id: str,
        reason: Literal["contradiction", "hallucination"],
        claim: Optional[Claim] = None,
        sub_question: Optional[str] = None,
        original_query: Optional[str] = None
    ) -> ResearchAgentOutput:
        """Asynchronous wrapper around re_research_output for FastAPI / LangGraph."""
        return await asyncio.to_thread(
            self.re_research_output,
            claim_id,
            reason,
            claim,
            sub_question,
            original_query
        )
