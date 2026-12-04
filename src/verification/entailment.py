from __future__ import annotations
import json
import re
import logging
import torch
from typing import Dict, Any, Literal

logger = logging.getLogger(__name__)

ENTAILEMENT_SYSTEM_PROMPT = """You are FactForge, a rigorous semantic entailment engine.
Use ONLY the supplied source passage to verify the claim.

VERDICT RULES:
1. SUPPORTED: All material assertions of the claim are directly established by the source evidence.
2. CONTRADICTED: The evidence directly conflicts with at least one material part of the claim (e.g. incorrect dates, numbers, entities, or direct negation).
3. INSUFFICIENT_EVIDENCE: The evidence discusses the general topic but does not establish or refute the specific claim.

Strict Constraints:
- Do not assume missing information is true.
- Quotations must be exact substrings from the source evidence.
- Return ONLY valid JSON.
"""


class EntailmentChecker:
    """Evaluates claim-source entailment using Qwen2.5-7B-Instruct."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def evaluate(self, claim_text: str, source_title: str, source_url: str, passage: str, original_quote: str) -> Dict[str, Any]:
        user_prompt = f"""CLAIM:
{claim_text}

SOURCE TITLE: {source_title}
SOURCE URL: {source_url}

ORIGINAL QUOTATION RECORDED BY RESEARCH AGENT:
{original_quote}

FETCHED SOURCE PASSAGE:
{passage}

Return JSON with exactly this structure:
{{
    "verdict": "SUPPORTED | CONTRADICTED | INSUFFICIENT_EVIDENCE",
    "reasoning": "Detailed technical explanation",
    "evidence_quote": "Exact quotation from the fetched passage supporting or contradicting the claim",
    "claim_components": [
        {{"component_text": "sub-part of claim", "status": "SUPPORTED", "reason": "why"}}
    ],
    "hallucination_risk": "LOW | MEDIUM | HIGH",
    "hallucination_reasons": ["any unsupported statements or entity mismatches"],
    "confidence": 0.95
}}
"""
        messages = [
            {"role": "system", "content": ENTAILEMENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=600,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated = outputs[0][inputs["input_ids"].shape[-1]:]
        response_text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        # Clean markdown code blocks if present
        if response_text.startswith("```"):
            response_text = response_text.split("\n", 1)[-1]
            response_text = response_text.rsplit("```", 1)[0].strip()

        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            # Fallback robust JSON extractor
            decoder = json.JSONDecoder()
            result = None
            for i, char in enumerate(response_text):
                if char == "{":
                    try:
                        result, _ = decoder.raw_decode(response_text[i:])
                        break
                    except json.JSONDecodeError:
                        continue
            if not isinstance(result, dict):
                raise ValueError(f"Failed to parse valid JSON from Qwen response: {response_text}")

        return result