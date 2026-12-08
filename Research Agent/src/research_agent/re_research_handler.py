"""1.4 Re-Research Handler (Retry Path for Self-Correction).

Handles the self-correction loop when Member 2 (Sanjana) or Member 3 (Anushka/Shwaas)
flags a claim as either 'hallucination' or 'contradiction'.

Rules from FactForge Rubric (Page 4):
1. reason == 'hallucination' -> Discard the claim entirely, re-run retrieval + extraction from scratch
   for that sub-question with a broader search query.
2. reason == 'contradiction' -> Fetch 1-2 additional independent sources specifically to try to break the tie,
   rather than starting over.
3. Cap: Strictly capped at 2 retries per claim before marking it permanently unresolved.
"""

from __future__ import annotations
import logging
from typing import Dict, List, Literal, Optional, Tuple
from .schemas import Claim, Source
from .search_engine import DuckDuckGoSearcher
from .claim_extractor import ClaimExtractor
from .llm.base import BaseLLMClient

logger = logging.getLogger(__name__)


class ReResearchHandler:
    """Manages the self-correction retry path for flagged claims."""

    MAX_RETRIES = 2

    def __init__(
        self,
        searcher: Optional[DuckDuckGoSearcher] = None,
        extractor: Optional[ClaimExtractor] = None,
        llm_client: Optional[BaseLLMClient] = None
    ):
        self.searcher = searcher or DuckDuckGoSearcher()
        self.extractor = extractor or ClaimExtractor(llm_client=llm_client)
        # In-memory registry tracking retry counts per claim ID: {claim_id: int}
        self.retry_counts: Dict[str, int] = {}
        # Registry of known claims and their sub-questions: {claim_id: (Claim, sub_question_text)}
        self.claim_registry: Dict[str, tuple[Claim, str]] = {}
        # Monotonic ID counters for retry runs so SRC/CLM IDs never collide with initial or prior retries
        self._next_retry_source_idx: int = 900
        self._next_retry_claim_idx: int = 900

    def sync_counters(self, min_source_idx: int, min_claim_idx: int) -> None:
        """Advances retry ID counters past any already-issued initial source/claim IDs."""
        self._next_retry_source_idx = max(self._next_retry_source_idx, min_source_idx)
        self._next_retry_claim_idx = max(self._next_retry_claim_idx, min_claim_idx)

    def register_claim(self, claim: Claim, sub_question_text: str) -> None:
        """Registers a claim in the handler's memory so re_research can look up its context."""
        self.claim_registry[claim.claim_id] = (claim, sub_question_text)

    def get_retry_count(self, claim_id: str) -> int:
        """Returns the number of retries already performed for this claim."""
        return self.retry_counts.get(claim_id, 0)

    def _anchor_entities(self, query: str, sub_question: str) -> str:
        """Ensures target entities from sub_question are preserved at the front of retry queries."""
        import re
        entities = []
        sq_tokens = re.findall(r'\b[A-Za-z0-9][A-Za-z0-9\.\-]*\b', sub_question)
        generic = {"what", "when", "where", "which", "who", "why", "how", "is", "are", "was", "were", "describe", "list", "determine", "explain"}
        for idx, tok in enumerate(sq_tokens):
            if tok.lower() in generic:
                continue
            if (tok.isupper() and len(tok) >= 2) or any(c.isupper() for c in tok[1:]) or (idx > 0 and tok[0].isupper() and len(tok) >= 3):
                if tok.lower() not in [e.lower() for e in entities]:
                    entities.append(tok)

        q_lower = query.lower()
        missing = [e for e in entities[:2] if not re.search(rf'\b{re.escape(e.lower())}\b', q_lower)]
        if missing:
            return f"{' '.join(missing)} {query}".strip()
        return query

    def formulate_adversarial_query(self, claim_text: str, sub_question: str) -> str:
        """Generates a targeted tie-breaking query anchored on sub-question entities."""
        cleaned_claim = self.searcher.clean_search_query(claim_text)
        anchored = self._anchor_entities(cleaned_claim, sub_question)
        tokens = anchored.split()
        core = " ".join(tokens[:7]) if len(tokens) > 7 else anchored
        return f"{core} benchmark evidence"

    def formulate_broader_query(self, sub_question: str) -> str:
        """Generates a broader query for hallucination recovery anchored on sub-question entities."""
        cleaned_sq = self.searcher.clean_search_query(sub_question)
        anchored = self._anchor_entities(cleaned_sq, sub_question)
        tokens = anchored.split()
        core = " ".join(tokens[:7]) if len(tokens) > 7 else anchored
        return f"{core} guide documentation"

    def re_research(
        self,
        claim_id: str,
        reason: Literal["contradiction", "hallucination"],
        claim: Optional[Claim] = None,
        sub_question: Optional[str] = None
    ) -> List[Claim]:
        """1.4 / 1.5 Deliverable: re_research(claim_id: str, reason: str) -> list[Claim]

        Executes the self-correction retry logic based on the flagged reason.
        """
        _, claims, _, _, _, _ = self.re_research_with_sources(
            claim_id=claim_id,
            reason=reason,
            claim=claim,
            sub_question=sub_question
        )
        return claims

    def re_research_with_sources(
        self,
        claim_id: str,
        reason: Literal["contradiction", "hallucination"],
        claim: Optional[Claim] = None,
        sub_question: Optional[str] = None
    ) -> Tuple[List[Source], List[Claim], str, str, int, bool]:
        """Executes self-correction retry and returns both newly fetched Sources and extracted Claims.

        Returns:
            (sources, claims, query_used, resolved_sub_question, attempt_number, cap_reached)
        """
        current_retries = self.get_retry_count(claim_id)
        if current_retries >= self.MAX_RETRIES:
            logger.warning(
                f"Claim {claim_id} has reached maximum retry cap ({self.MAX_RETRIES}). "
                "Marking permanently unresolved without further re-research."
            )
            resolved_sq = sub_question or (
                self.claim_registry[claim_id][1] if claim_id in self.claim_registry else ""
            )
            return [], [], "", resolved_sq, current_retries, True

        attempt_num = current_retries + 1
        self.retry_counts[claim_id] = attempt_num
        logger.info(
            f"Executing re-research for claim {claim_id} (Attempt {attempt_num}/{self.MAX_RETRIES}, "
            f"Reason: '{reason}')"
        )

        target_claim: Optional[Claim] = claim
        target_sq: str = sub_question or ""

        if not target_claim and claim_id in self.claim_registry:
            target_claim, registered_sq = self.claim_registry[claim_id]
            if not target_sq:
                target_sq = registered_sq

        if not target_claim:
            logger.warning(f"Claim {claim_id} not found in registry and no context provided. Cannot re-research.")
            return [], [], "", target_sq, attempt_num, False

        if not target_sq:
            target_sq = target_claim.claim_text

        if reason not in ("hallucination", "contradiction"):
            logger.error(f"Unknown re-research reason: '{reason}'. Expected 'hallucination' or 'contradiction'.")
            return [], [], "", target_sq, attempt_num, False

        sources, claims, query_used = self._run_retry_branch(claim_id, target_claim, target_sq, reason)
        return sources, claims, query_used, target_sq, attempt_num, False

    def _run_retry_branch(
        self,
        claim_id: str,
        claim: Claim,
        sub_question: str,
        reason: Literal["contradiction", "hallucination"]
    ) -> Tuple[List[Source], List[Claim], str]:
        """Shared retry execution for both hallucination recovery and contradiction tie-breaking."""
        if reason == "hallucination":
            logger.info(f"Hallucination detected for {claim_id}. Discarding original claim and re-running from scratch.")
            query_used = self.formulate_broader_query(sub_question)
            target_n = 3
        else:
            logger.info(f"Contradiction detected for {claim_id}. Fetching tie-breaking independent sources.")
            query_used = self.formulate_adversarial_query(claim.claim_text, sub_question)
            target_n = 2

        logger.info(f"Formulated {reason} search query: '{query_used}'")
        retrieved_sources = self.searcher.search_and_scrape(
            sub_question=query_used,
            n=target_n,
            start_index=self._next_retry_source_idx
        )
        if not retrieved_sources:
            logger.warning(f"No sources retrieved for {reason} query: {query_used}")
            return [], [], query_used

        unique_sources: List[Source] = []
        seen_urls: set[str] = set()
        seen_source_ids: set[str] = set()

        for src in retrieved_sources:
            if src.url in seen_urls:
                continue
            seen_urls.add(src.url)

            if not src.sub_question_id:
                src.sub_question_id = claim.sub_question_id

            if src.source_id in seen_source_ids:
                src.source_id = f"SRC-{self._next_retry_source_idx:03d}"
            seen_source_ids.add(src.source_id)
            self._next_retry_source_idx += 1
            unique_sources.append(src)

        extracted_claims: List[Claim] = []
        for src in unique_sources:
            claims_for_src = self.extractor.extract(
                source=src,
                sub_question=sub_question,
                sub_question_id=claim.sub_question_id,
                claim_start_idx=self._next_retry_claim_idx
            )
            self._next_retry_claim_idx += len(claims_for_src)
            for c in claims_for_src:
                extracted_claims.append(c)
                self.register_claim(c, sub_question)

        logger.info(
            f"Completed {reason} retry for {claim_id}: {len(unique_sources)} sources, "
            f"{len(extracted_claims)} claims extracted."
        )
        return unique_sources, extracted_claims, query_used
