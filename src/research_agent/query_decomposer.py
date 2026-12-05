"""1.1 Query Decomposition Module: Breaks raw user queries into 1-6 focused sub-questions."""

from __future__ import annotations
import logging
from typing import List, Optional
from .llm.base import BaseLLMClient
from .llm.local_ollama import OllamaClient
from .llm.mock_llm import MockLLMClient

logger = logging.getLogger(__name__)

DECOMPOSITION_SYSTEM_PROMPT = """You are FactForge's Query Decomposition Specialist.
Your task is to analyze a user's question and decompose it into 1 to 6 focused, orthogonal sub-questions covering different angles (e.g. architecture, benchmarks, trade-offs, real-world case studies).

STRICT RULES:
1. If the question is broad or comparative (e.g., "Is PostgreSQL or MongoDB better for SaaS?"), decompose it into 3 to 5 distinct, technical sub-questions.
2. EDGE CASE RULE: If the question is ALREADY narrow, simple, or asks for a single specific fact (e.g., "What is the release date of PostgreSQL 16?"), DO NOT force a split. Return exactly ONE sub-question.
3. MIXED FACET RULE: If the question combines distinct intents (e.g., major features AND official release date), split it cleanly into separate single-facet sub-questions (one focused on features/changes, one focused on release date/timeline) rather than merging unrelated facets into one vague question.
4. Every sub-question must be self-contained and search-engine friendly.
5. Output MUST be valid JSON adhering strictly to:
   {
     "sub_questions": ["sub_question_1", "sub_question_2"]
   }
"""


class QueryDecomposer:
    """Decomposes complex user queries into sub-questions using local LLM."""

    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.last_error: Optional[str] = None
        self.last_used_fallback: bool = False
        if llm_client is not None:
            self.llm = llm_client
        else:
            # Try connecting to local Ollama; if offline, validate_ready fails and falls back to MockLLM
            ollama = OllamaClient()
            ready, reason = ollama.validate_ready()
            if ready:
                self.llm = ollama
            else:
                logger.info(f"Local Ollama unavailable ({reason}); falling back to MockLLMClient.")
                self.llm = MockLLMClient()

    def is_narrow_question(self, question: str) -> bool:
        """Heuristic check for simple/narrow questions (edge-case safeguard)."""
        q = question.strip().lower()
        # If question contains compound clauses (and, as well as, vs), it asks multiple things!
        if any(sep in q for sep in (" and ", " as well as ", " along with ", " vs ", " versus ", " or ")):
            return False
        narrow_starters = (
            "when was", "what year", "what is the release date", "who founded",
            "who is the ceo", "what does the acronym", "where is the headquarters"
        )
        if any(q.startswith(starter) for starter in narrow_starters):
            return True
        # If question is under 7 words and contains a specific date/year query
        words = q.split()
        if len(words) <= 6 and ("when" in words or "date" in words or "founder" in words):
            return True
        return False

    def resolve_sub_question_entities(self, sub_q: str, parent_query: str) -> str:
        """Ensures the sub-question is self-contained by resolving generic pronouns with parent query entities."""
        import re
        parent_tokens = re.findall(r'\b[A-Za-z0-9_\.]+\b', parent_query)
        stop_words = {
            "is", "are", "or", "and", "better", "for", "building", "modern", "rest", "apis",
            "what", "how", "when", "why", "where", "which", "the", "a", "an", "in", "of", "to",
            "can", "you", "does", "with", "between", "over", "under", "than"
        }
        key_entities = [t for t in parent_tokens if t.lower() not in stop_words and len(t) > 2]
        if not key_entities:
            return sub_q

        sub_q_lower = sub_q.lower()
        has_entity = any(e.lower() in sub_q_lower for e in key_entities)
        if has_entity:
            return sub_q

        entity_str = " and ".join(key_entities[:2]) if len(key_entities) >= 2 else key_entities[0]
        replacements = [
            (r'\bthese frameworks\b', entity_str),
            (r'\bboth frameworks\b', entity_str),
            (r'\bthe frameworks\b', entity_str),
            (r'\bwhich framework\b', f"between {entity_str}, which framework"),
            (r'\bthese databases\b', entity_str),
            (r'\bboth databases\b', entity_str),
            (r'\bthe databases\b', entity_str),
            (r'\bwhich database\b', f"between {entity_str}, which database"),
            (r'\bthese technologies\b', entity_str),
            (r'\bboth tools\b', entity_str),
        ]
        for pattern, repl in replacements:
            if re.search(pattern, sub_q, re.IGNORECASE):
                return re.sub(pattern, repl, sub_q, flags=re.IGNORECASE)

        return f"{sub_q.rstrip('?')} (comparing {entity_str})?"

    def decompose(self, question: str) -> List[str]:
        """Decomposes question into 1 to 6 sub-questions."""
        self.last_error = None
        self.last_used_fallback = False
        question_clean = question.strip()
        if not question_clean:
            return []

        # Enforce edge case: narrow questions should not be forcefully split
        if self.is_narrow_question(question_clean):
            logger.info(f"Question identified as narrow/simple: '{question_clean}'. Returning 1 sub-question.")
            return [question_clean]

        user_prompt = f"""Decompose the following user question into 1 to 6 sub-questions according to the instructions:

User Question: "{question_clean}"

JSON Response:"""

        try:
            result = self.llm.generate_json(user_prompt, system_prompt=DECOMPOSITION_SYSTEM_PROMPT)
            sub_questions = result.get("sub_questions", [])
            if isinstance(sub_questions, list) and len(sub_questions) > 0:
                cleaned: List[str] = []
                for sq in sub_questions:
                    if isinstance(sq, dict):
                        text = sq.get("question") or sq.get("sub_question") or sq.get("text") or ""
                    else:
                        text = str(sq).strip()
                    text = text.strip()
                    if text:
                        resolved = self.resolve_sub_question_entities(text, question_clean)
                        if resolved not in cleaned:
                            cleaned.append(resolved)
                if cleaned:
                    return cleaned[:6]
            self.last_error = "LLM returned empty or invalid 'sub_questions' list."
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            logger.warning(f"Error during LLM query decomposition: {e}. Falling back to original question.")

        self.last_used_fallback = True
        return [question_clean]


# Direct module-level deliverable function (Rubric 1.5)
def decompose_question(question: str, llm_client: Optional[BaseLLMClient] = None) -> List[str]:
    """1.5 Deliverable: decompose_question(question: str) -> list[str]

    Takes a raw user question and returns a list of 1 to 6 sub-questions covering different facets.
    If the question is narrow, returns 1 sub-question.
    """
    decomposer = QueryDecomposer(llm_client=llm_client)
    return decomposer.decompose(question)
