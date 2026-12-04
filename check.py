from __future__ import annotations
import sys
import os

# Ensure the 'src' directory is added to Python's search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Import FactForge modules
from verification.independence import SourceIndependenceFilter
from verification.entailment import EntailmentChecker
from verification.schemas import VerificationResult

print("=" * 60)
print("STEP 0: ENVIRONMENT CHECK (CPU Mode)")
print("=" * 60)
device = "cpu"
print(f"Running execution device: {device}")

print("\n" + "=" * 60)
print("STEP 1: TESTING MODEL 2 (Source Independence Filter: all-MiniLM-L6-v2)")
print("=" * 60)
independence_filter = SourceIndependenceFilter("all-MiniLM-L6-v2")

sample_passages = [
    {
        "source_id": "SRC-001",
        "domain": "postgresql.org",
        "passage": "PostgreSQL is a powerful, open source object-relational database system with advanced features."
    },
    {
        "source_id": "SRC-002",
        "domain": "postgresql.org",
        "passage": "PostgreSQL is a powerful, open source object-relational database system with advanced features."
    },
    {
        "source_id": "SRC-003",
        "domain": "mongodb.com",
        "passage": "MongoDB is a document database designed for ease of use and scaling."
    }
]

filtered_sources = independence_filter.filter_independent_sources(sample_passages, threshold=0.90)
print(f"Original source count: {len(sample_passages)}")
print(f"Retained independent sources: {[s['source_id'] for s in filtered_sources]}")
assert len(filtered_sources) == 2, "Independence filter failed to remove duplicate source!"
print("✓ Model 2 (all-MiniLM-L6-v2) working correctly and filtering duplicates.")

print("\n" + "=" * 60)
print("STEP 2: LOADING MODEL 1 (Semantic Entailment Engine: Qwen2.5-7B-Instruct on CPU)")
print("=" * 60)

MODEL_ID = os.environ.get("FACTFORGE_MODEL", "Qwen/Qwen2.5-7B-Instruct")

print(f"Loading Tokenizer for {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

print(f"Loading Model {MODEL_ID} in standard precision (CPU mode, this may take a moment)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float32,
    trust_remote_code=True
)
model.eval()
print("✓ Model 1 loaded successfully on CPU!")

print("\n" + "=" * 60)
print("STEP 3: TESTING MODEL 1 (Semantic Entailment Evaluation)")
print("=" * 60)

entailment_checker = EntailmentChecker(model, tokenizer)

test_claim = "PostgreSQL is an open source object-relational database system."
test_passage = "PostgreSQL is a powerful, open source object-relational database system with over 35 years of active development."
test_title = "PostgreSQL: About"
test_url = "https://www.postgresql.org/about/"
test_quote = "open source object-relational database system"

print(f"Evaluating Claim : '{test_claim}'")
print(f"Against Passage  : '{test_passage}'")

evaluation_result = entailment_checker.evaluate(
    claim_text=test_claim,
    source_title=test_title,
    source_url=test_url,
    passage=test_passage,
    original_quote=test_quote
)

print("\nModel 1 Structured JSON Output:")
print(json.dumps(evaluation_result, indent=2))

verdict = evaluation_result.get("verdict")
print(f"\nEntailment Verdict Result: {verdict}")
assert verdict in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"), "Invalid verdict format returned!"
print("✓ Model 1 (Qwen2.5-7B-Instruct) entailment evaluation working correctly.")

print("\n" + "=" * 60)
print(" ALL STEP-BY-STEP VERIFICATION CHECKS PASSED SUCCESSFULLY!")
print("=" * 60)