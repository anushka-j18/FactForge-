"""Deterministic Mock LLM Client for unit testing and offline development."""

from __future__ import annotations
from typing import Any, Dict, Optional
import re
from .base import BaseLLMClient


class MockLLMClient(BaseLLMClient):
    """Provides realistic, deterministic JSON responses without requiring a live model."""

    def is_available(self) -> bool:
        return True

    def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        prompt_lower = prompt.lower()

        # 1. Query Decomposition Mode
        if "sub_questions" in prompt_lower or "decompose" in prompt_lower:
            return self._mock_decomposition(prompt)

        # 2. Claim Extraction Mode
        if "claim" in prompt_lower or "atomic" in prompt_lower:
            return self._mock_claim_extraction(prompt)

        return {"status": "success", "result": "mock_response"}

    def _mock_decomposition(self, prompt: str) -> Dict[str, Any]:
        # Extract the user question cleanly if wrapped in prompt template
        match = re.search(r'User Question:\s*"([^"]+)"', prompt)
        q = match.group(1).strip() if match else prompt.strip()
        q_lower = q.lower()

        has_date_term = any(
            term in q_lower
            for term in ["release date", "what year", "who founded", "when was", "officially released"]
        )
        has_compound_connector = any(
            sep in q_lower for sep in [" and ", " as well as ", " along with "]
        )
        if has_date_term and has_compound_connector and any(
            term in q_lower
            for term in [
                "feature",
                "features",
                "architecture",
                "benchmark",
                "capabilities",
                "changes",
                "introduced",
            ]
        ):
            topic = re.sub(r"^.*?\b(?:in|of|for)\s+", "", q, flags=re.IGNORECASE)
            topic = topic.split(",")[0].split(" and ")[0].strip(" ?.") or q.strip(" ?.")
            return {
                "sub_questions": [
                    f"What are the major features and changes introduced in {topic}?",
                    f"When was {topic} officially released?",
                ]
            }

        if has_date_term and not has_compound_connector:
            return {
                "sub_questions": [q]
            }

        if "postgresql" in q_lower and "mongodb" in q_lower:
            return {
                "sub_questions": [
                    "How do PostgreSQL and MongoDB compare in ACID transaction guarantees for multi-tenant SaaS?",
                    "What are the horizontal and vertical scaling benchmarks for PostgreSQL vs MongoDB write workloads?",
                    "How do JSON/document querying and schema flexibility compare in PostgreSQL JSONB vs MongoDB?"
                ]
            }

        if "vit" in q_lower and "school" in q_lower:
            return {
                "sub_questions": [
                    "Is Vellore Institute of Technology legally recognized as a university or a secondary school?",
                    "What academic internal schools exist within Vellore Institute of Technology?",
                    "Are there secondary or K-12 educational institutions named VIT?"
                ]
            }

        return {
            "sub_questions": [
                f"What is the foundational architecture and primary capabilities of {q}?",
                f"What are the key performance benchmarks and operational trade-offs for {q}?",
                f"What are the real-world use cases and industry recommendations regarding {q}?"
            ]
        }

    def _mock_claim_extraction(self, prompt: str) -> Dict[str, Any]:
        passage_match = re.search(r"Passage:\s*(.+)", prompt, re.DOTALL)
        passage = passage_match.group(1) if passage_match else prompt

        raw_sentences = [s.strip() for s in re.split(r"[.\n]", passage) if len(s.strip()) > 35]

        informative_sentences = []
        for s in raw_sentences:
            s_lower = s.lower()
            if any(term in s_lower for term in ["wikipedia", "|", "author", "a practical guide", "a practical comparison", "skip to content"]):
                continue
            if any(verb in s_lower.split() for verb in ["is", "are", "improves", "supports", "provides", "features", "offers", "scales", "handles", "reduces"]):
                informative_sentences.append(s)

        if not informative_sentences:
            informative_sentences = [s for s in raw_sentences if len(s.split()) >= 6]

        claims = []
        for sentence in informative_sentences[:3]:
            claims.append({
                "claim": f"{sentence.rstrip('.')}.",
                "quote": sentence[:min(len(sentence), 240)]
            })

        if not claims:
            claims.append({
                "claim": "PostgreSQL provides transactional consistency and JSONB indexing for multi-tenant systems.",
                "quote": passage[:min(len(passage), 60)] if passage else "transactional consistency"
            })

        return {"claims": claims}
