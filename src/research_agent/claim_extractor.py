"""1.3 Claim Extraction Module: Extracts atomic, self-contained claims with verbatim quote grounding and title filtering."""

from __future__ import annotations
import logging
import re
from typing import List, Optional
from src.data.text_normalization import (
    extract_meaningful_tokens,
    is_substantive_quote,
    strip_leading_navigation_lines,
)
from .schemas import Source, Claim
from .llm.base import BaseLLMClient
from .llm.local_ollama import OllamaClient
from .llm.mock_llm import MockLLMClient

logger = logging.getLogger(__name__)

CLAIM_EXTRACTION_SYSTEM_PROMPT = """You are FactForge's Atomic Claim Extraction Specialist.
Your mission is to analyze a raw source passage and extract a list of discrete, atomic factual claims that answer the specified sub-question.

STRICT EXTRACTION RULES:
1. ATOMIC & FACTUAL: Each claim must express exactly ONE testable fact, benchmark, or technical assertion.
2. NO HEADERS OR METADATA: Do NOT extract titles, article subtitles, author names, navigation text, or generic intros (e.g. "A practical comparison of...").
3. SELF-CONTAINED: Every claim must be an independent sentence. Resolve all pronouns ("it", "this", "the database", "they") into explicit nouns (e.g. "PostgreSQL", "MongoDB", "Vellore Institute of Technology") so the claim can be verified in isolation.
4. VERBATIM GROUNDING: For each claim, you MUST provide the `exact_quote` from the raw passage that directly supports it. Copy only 1-2 relevant sentences, never navigation menus, headings (like "On this page"), or entire multi-paragraph sections, and NEVER paraphrase the quote.
5. RELEVANCE & NO FABRICATION: If the passage does not discuss the technical topic or entities in the sub-question, return an empty list `{"claims": []}`. NEVER fabricate or force a connection between unrelated text (such as theatrical/human performance or general philosophy) and the database sub-question.
6. Output MUST be valid JSON adhering strictly to:
   {
     "claims": [
       {
         "claim": "Full self-contained sentence with explicit nouns",
         "quote": "Exact substring from the passage"
       }
     ]
   }
"""


class ClaimExtractor:
    """Extracts atomic, grounded factual claims from Source documents."""

    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.last_error: Optional[str] = None
        if llm_client is not None:
            self.llm = llm_client
        else:
            ollama = OllamaClient()
            ready, reason = ollama.validate_ready()
            if ready:
                self.llm = ollama
            else:
                logger.info(f"Local Ollama unavailable ({reason}); falling back to MockLLMClient.")
                self.llm = MockLLMClient()

    def is_boilerplate_or_title(self, text: str, source: Source) -> bool:
        """Filters out titles, author lines, and non-factual introductory text."""
        t_clean = text.strip().lower()

        # 1. Matches page title
        if source.title and t_clean == source.title.strip().lower():
            return True

        # 2. Contains author or site pipe markers like "... | Rohit Raj" or "Wikipedia"
        if "|" in text or t_clean.endswith("- wikipedia"):
            return True

        # 3. Common introductory metadata phrases
        meta_phrases = (
            "a practical guide", "a practical comparison", "jump to content",
            "from wikipedia", "table of contents", "all rights reserved",
            "published on", "written by", "read time", "click here"
        )
        if any(phrase in t_clean for phrase in meta_phrases):
            return True

        # 4. Too short to be a factual proposition
        words = t_clean.split()
        if len(words) < 5:
            return True

        return False

    def verify_quote_grounding(self, quote: str, raw_text: str) -> bool:
        """Verifies that the extracted quote is genuinely grounded in the raw source text."""
        if not quote or not raw_text:
            return False

        if quote.strip().lower() in raw_text.lower():
            return True

        clean_quote = " ".join(quote.strip().lower().split())
        clean_text = " ".join(raw_text.lower().split())
        return clean_quote in clean_text

    def extract(
        self,
        source: Source,
        sub_question: str,
        sub_question_id: str = "SUB-001",
        claim_start_idx: int = 1,
        max_claims: Optional[int] = None,
    ) -> List[Claim]:
        """Extracts atomic claims from a Source object."""
        if not source.raw_text or len(source.raw_text.strip()) < 50:
            logger.warning(f"Source {source.source_id} has insufficient text for claim extraction.")
            return []

        passage_snippet = source.raw_text[:4000]

        user_prompt = f"""Sub-Question: "{sub_question}"
Source: {source.title} ({source.domain})

Passage:
{passage_snippet}

Extract the atomic claims and exact quotes answering this sub-question as JSON:"""

        self.last_error = None
        try:
            result = self.llm.generate_json(user_prompt, system_prompt=CLAIM_EXTRACTION_SYSTEM_PROMPT)
            raw_claims = result.get("claims", [])
            if not isinstance(raw_claims, list):
                self.last_error = f"Extractor LLM returned non-list 'claims' field ({type(raw_claims).__name__})."
                return []
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            logger.error(f"Error calling LLM for claim extraction on {source.source_id}: {e}")
            return []

        validated_claims: List[Claim] = []
        idx = claim_start_idx
        rejected_ungrounded = 0
        rejected_semantic = 0
        rejected_offtopic = 0

        for item in raw_claims:
            if max_claims is not None and len(validated_claims) >= max_claims:
                break

            claim_text = item.get("claim", "").strip()
            exact_quote = item.get("quote", "").strip()

            if not claim_text:
                continue

            # Skip titles, author headers, and introductory fluff
            if self.is_boilerplate_or_title(claim_text, source):
                logger.debug(f"Filtered out title/boilerplate claim: '{claim_text}'")
                continue

            if not exact_quote:
                exact_quote = claim_text
            else:
                trimmed_quote = strip_leading_navigation_lines(exact_quote)
                if trimmed_quote and self.verify_quote_grounding(trimmed_quote, source.raw_text):
                    exact_quote = trimmed_quote

            # Skip navigation text, headings, labels, and non-substantive fragments
            if not is_substantive_quote(exact_quote):
                logger.debug(f"Filtered out non-substantive or navigation quote: '{exact_quote}'")
                continue

            # STRICT ZERO-HALLUCINATION RULE:
            # If the quote does not physically exist in the source text, DISCARD the claim entirely!
            is_grounded = self.verify_quote_grounding(exact_quote, source.raw_text)
            if not is_grounded:
                rejected_ungrounded += 1
                logger.debug(f"Discarding ungrounded claim on {source.source_id}: '{claim_text}'")
                continue

            # Semantic Grounding: Quote must share meaningful tokens/dates with the claim
            claim_tokens = extract_meaningful_tokens(claim_text)
            quote_tokens = extract_meaningful_tokens(exact_quote)
            if claim_tokens and quote_tokens and not (claim_tokens & quote_tokens):
                rejected_semantic += 1
                logger.debug(f"Discarding semantic-mismatch claim on {source.source_id}: '{claim_text}'")
                continue

            # Topic Relevance Guard: Claim must relate to the sub-question topic (prevents off-topic grammar/YouTube claims)
            sub_q_stop = {
                "what", "how", "why", "when", "where", "which", "are", "the", "key",
                "between", "terms", "from", "for", "with", "that", "this", "and", "can",
                "you", "does", "have", "has", "each", "other", "into", "also", "their",
                "there", "about", "over", "under", "comparing"
            }
            sub_q_tokens = {w.lower() for w in re.findall(r'\b[a-zA-Z]{3,}\b', sub_question)} - sub_q_stop
            if sub_q_tokens and claim_tokens and not (claim_tokens & sub_q_tokens):
                rejected_offtopic += 1
                logger.debug(f"Discarding off-topic claim on {source.source_id}: '{claim_text}'")
                continue

            claim = Claim(
                claim_id=f"CLM-{idx:03d}",
                sub_question_id=sub_question_id,
                source_id=source.source_id,
                claim_text=claim_text,
                exact_quote=exact_quote,
                confidence_at_retrieval=0.95
            )
            validated_claims.append(claim)
            idx += 1

        total_rejected = rejected_ungrounded + rejected_semantic + rejected_offtopic
        if total_rejected:
            logger.debug(
                f"Extraction summary for {source.source_id} ({sub_question_id}): "
                f"kept={len(validated_claims)}, discarded={total_rejected} "
                f"(ungrounded={rejected_ungrounded}, semantic={rejected_semantic}, off_topic={rejected_offtopic})."
            )

        return validated_claims


def extract_claims(
    source: Source,
    sub_question: str,
    sub_question_id: str = "SUB-001",
    llm_client: Optional[BaseLLMClient] = None
) -> List[Claim]:
    extractor = ClaimExtractor(llm_client=llm_client)
    return extractor.extract(source=source, sub_question=sub_question, sub_question_id=sub_question_id)
