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
import logging
from typing import List, Literal, Optional
from datetime import datetime, timezone

from .schemas import Claim, Source, SubQuestion, ResearchAgentOutput
from .query_decomposer import QueryDecomposer, decompose_question
from .search_engine import DuckDuckGoSearcher, search_sources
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
        model: Optional[str] = None
    ):
        # Resolve LLM client (Ollama with automatic Mock fallback)
        if llm_client is not None:
            self.llm = llm_client
        else:
            ollama = OllamaClient(model=model)
            if ollama.is_available():
                self.llm = ollama
            else:
                self.llm = MockLLMClient()

        self.searcher = searcher or DuckDuckGoSearcher()
        self.extractor = extractor or ClaimExtractor(llm_client=self.llm)
        self.decomposer = decomposer or QueryDecomposer(llm_client=self.llm)
        self.re_research_handler = ReResearchHandler(
            searcher=self.searcher,
            extractor=self.extractor,
            llm_client=self.llm
        )
        self.default_sources_per_sq = default_sources_per_sq
        self._last_original_query: str = ""

    def run(self, question: str, sources_per_sub_question: Optional[int] = None) -> ResearchAgentOutput:
        """Executes the full research pipeline across all sub-questions synchronously."""
        n_sources = sources_per_sub_question or self.default_sources_per_sq
        self._last_original_query = question
        logger.info(f"Starting FactForge Research Pipeline for query: '{question}' (sources/sq: {n_sources})")

        # 1. Query Decomposition
        raw_sub_questions = self.decomposer.decompose(question)
        logger.info(f"Decomposed query into {len(raw_sub_questions)} sub-questions.")

        sub_question_models: List[SubQuestion] = []
        all_sources: List[Source] = []
        all_claims: List[Claim] = []

        seen_urls: set[str] = set()
        source_counter = 1
        claim_counter = 1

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
            sources = self.searcher.search_and_scrape(
                sub_question=sq_text,
                n=n_sources,
                start_index=source_counter
            )

            for src in sources:
                if src.url in seen_urls:
                    continue
                seen_urls.add(src.url)
                if not src.sub_question_id:
                    src.sub_question_id = sq_id
                all_sources.append(src)
                source_counter += 1

                # 3. Extract atomic claims from each source
                claims = self.extractor.extract(
                    source=src,
                    sub_question=sq_text,
                    sub_question_id=sq_id,
                    claim_start_idx=claim_counter
                )

                for c in claims:
                    all_claims.append(c)
                    claim_counter += 1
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
        original_query: Optional[str] = None
    ) -> ResearchAgentOutput:
        """Executes self-correction retry and returns a complete ResearchAgentOutput with Sources and Claims.

        Intended for Track 3 (Anushka) and Track 2 (Sanjana) so retry verification receives both
        the newly scraped Source records (raw_text) and the extracted Claim records.
        """
        sources, claims, query_used, resolved_sq, attempt_num, cap_reached = (
            self.re_research_handler.re_research_with_sources(
                claim_id=claim_id,
                reason=reason,
                claim=claim,
                sub_question=sub_question
            )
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
