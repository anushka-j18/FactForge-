"""1.3 Claim Extraction Module: Extracts atomic, self-contained claims with verbatim quote grounding and title filtering."""

from __future__ import annotations
import logging
import re
from typing import List, Optional
from src.data.text_normalization import (
    are_claim_dates_and_numbers_grounded_in_quote,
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
4. VERBATIM GROUNDING & EXACT VERSIONING: For each claim, you MUST provide the `exact_quote` from the raw passage that directly supports it. Copy only 1-2 relevant sentences, never navigation menus, headings (like "On this page"), or entire multi-paragraph sections, NEVER paraphrase the quote, preserve exact software/product version numbers without truncating or generalizing patch versions (e.g. keep `3.14.4` distinct from `3.14`, keep `16.4` distinct from `16`), and ensure every date, year, version, and metric asserted in `claim` appears accurately in `quote` and matches the source scope.
5. FACET ALIGNMENT & NO FABRICATION: Answer the exact sub-question asked.
   - If the sub-question asks about features, architecture, benchmarks, or changes, extract distinct atomic claims specifically about those features/benchmarks/changes — do NOT extract a bare release-date claim unless the sub-question asks when something was released.
   - If the sub-question asks about a release date, timeline, schedule, or when something occurred, extract ONLY claims containing the relevant date/year/timeline facts — do NOT extract unrelated feature, architecture, or capability claims.
   - If the passage does not discuss the technical topic or facts requested by the sub-question, return an empty list `{"claims": []}`. NEVER fabricate or force a connection between unrelated text and the sub-question.
6. MULTI-CLAIM COVERAGE: When a passage describes multiple distinct relevant facts or features, extract multiple discrete atomic claims (one fact per claim) rather than only the opening headline.
7. Output MUST be valid JSON adhering strictly to:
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

    @staticmethod
    def _select_relevant_passage(raw_text: str, sub_question: str, max_chars: int = 4000) -> str:
        """Select a bounded excerpt prioritizing opening intro plus blocks matching sub-question facets."""
        text = (raw_text or "").strip()
        if len(text) <= max_chars:
            return text

        sq_tokens = extract_meaningful_tokens(sub_question)
        blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
        if len(blocks) <= 1:
            return text[:max_chars]

        selected: List[int] = [0]
        used = len(blocks[0])
        if used > 1200:
            return text[:max_chars]

        scored: List[tuple[float, int]] = []
        for idx in range(1, len(blocks)):
            btok = extract_meaningful_tokens(blocks[idx])
            overlap = len(sq_tokens & btok) / max(1, len(sq_tokens))
            scored.append((overlap, idx))

        for _, idx in sorted(scored, key=lambda row: (row[0], -row[1]), reverse=True):
            block = blocks[idx]
            needed = len(block) + 2
            if used + needed <= max_chars:
                selected.append(idx)
                used += needed

        selected.sort()
        excerpt = "\n\n".join(blocks[i] for i in selected)
        return excerpt[:max_chars]

    _CALENDAR_DATE_OR_YEAR_RE = re.compile(
        r"\b(?:19|20)\d{2}\b|"
        r"\b(?:jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|"
        r"aug|august|sep|sept|september|oct|october|nov|november|dec|december)\.?\s+\d{1,2}\b|"
        r"\b\d{4}-\d{2}-\d{2}\b",
        re.IGNORECASE,
    )

    @classmethod
    def _is_off_facet_claim(
        cls, claim_text: str, sub_question: str, source_raw_text: str = ""
    ) -> bool:
        """
        Enforce symmetric facet alignment between a sub-question and an extracted claim.

        1) Feature/benchmark/architecture sub-questions reject bare release-date claims.
        2) Date/when/timeline sub-questions reject dateless feature/overview claims when the
           source itself contains a calendar date or year.
        """
        sq_low = (sub_question or "").lower()
        date_intent_terms = (
            "when", "date", "release date", "released", "timeline",
            "schedule", "year", "founded", "end of life", "eol",
        )
        non_date_intent_terms = (
            "feature", "features", "new", "added", "introduced", "change",
            "changes", "architecture", "benchmark", "benchmarks", "performance",
            "capability", "capabilities", "improvement", "improvements",
        )
        has_date_intent = any(term in sq_low for term in date_intent_terms)
        has_non_date_intent = any(term in sq_low for term in non_date_intent_terms)
        claim_low = (claim_text or "").lower()

        # Direction A: Feature/benchmark sub-question must not substitute bare release dates.
        if has_non_date_intent and not has_date_intent:
            is_release_date_claim = bool(
                re.search(
                    r"\b(?:was\s+|became\s+)?(?:officially\s+)?released\s+on\b|\brelease\s+date\b",
                    claim_low,
                )
            )
            if not is_release_date_claim:
                return False
            feature_predicates = (
                "introduces", "adds", "includes", "supports", "improves",
                "enables", "provides", "reduces", "increases", "faster",
            )
            return not any(pred in claim_low for pred in feature_predicates)

        # Direction B: Date/when sub-question must not pull dateless feature/overview claims
        # when the underlying source text actually provides date/year evidence.
        if has_date_intent and not has_non_date_intent:
            if source_raw_text.strip() and not cls._CALENDAR_DATE_OR_YEAR_RE.search(source_raw_text):
                return False
            has_claim_date = bool(cls._CALENDAR_DATE_OR_YEAR_RE.search(claim_text or ""))
            return not has_claim_date

        return False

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

        passage_snippet = self._select_relevant_passage(source.raw_text, sub_question, max_chars=4000)
        count_hint = (
            f"up to {max_claims} distinct atomic claims"
            if max_claims is not None and max_claims > 0
            else "the atomic claims"
        )

        user_prompt = f"""Sub-Question: "{sub_question}"
Source: {source.title} ({source.domain})

Passage:
{passage_snippet}

Extract {count_hint} and exact quotes directly answering this sub-question as JSON:"""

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

            # Semantic & numeric/date grounding: Quote must share meaningful tokens and any dates/years/metrics
            claim_tokens = extract_meaningful_tokens(claim_text)
            quote_tokens = extract_meaningful_tokens(exact_quote)
            if claim_tokens and quote_tokens and not (claim_tokens & quote_tokens):
                rejected_semantic += 1
                logger.debug(f"Discarding semantic-mismatch claim on {source.source_id}: '{claim_text}'")
                continue

            lead_context = strip_leading_navigation_lines(source.raw_text or "")[:300]
            if not are_claim_dates_and_numbers_grounded_in_quote(
                claim_text,
                exact_quote,
                source_title=source.title,
                source_context=lead_context,
            ):
                rejected_semantic += 1
                logger.debug(
                    f"Discarding claim with ungrounded date/metric/version on {source.source_id}: '{claim_text}'"
                )
                continue

            if self._is_off_facet_claim(claim_text, sub_question, source.raw_text):
                rejected_offtopic += 1
                logger.debug(
                    f"Discarding off-facet claim for '{sub_question}' on {source.source_id}: '{claim_text}'"
                )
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
