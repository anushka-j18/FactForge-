"""CLI Runner for testing FactForge Research Agent across all phases.

Supports:
- Quick mode: Runs decomposition, searches top sub-question, extracts claims from top source.
- Full mode (--full): Runs complete end-to-end pipeline across all sub-questions using ResearchAgent.
- Self-correction test (--test-re-research): Simulates a verification feedback loop (contradiction / hallucination).
- Export (--export file.json): Dumps structured ResearchAgentOutput JSON for Sanjana / Shwaas.
"""

import argparse
import json
import logging
from src.research_agent.agent import ResearchAgent
from src.research_agent.query_decomposer import decompose_question
from src.research_agent.search_engine import search_sources
from src.research_agent.claim_extractor import extract_claims

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="FactForge Research Agent CLI")
    parser.add_argument(
        "--query",
        type=str,
        default="Is PostgreSQL or MongoDB better for a scalable SaaS application?",
        help="User question to process"
    )
    parser.add_argument(
        "--num-sources",
        type=int,
        default=3,
        help="Number of diverse sources to retrieve per sub-question (default: 3)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Ollama model tag (e.g. qwen2.5:3b, qwen2.5:7b, factforge-model)"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full pipeline across all sub-questions using master ResearchAgent"
    )
    parser.add_argument(
        "--test-re-research",
        action="store_true",
        help="Simulate self-correction callback for contradiction and hallucination"
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Path to export the final ResearchAgentOutput as JSON"
    )
    args = parser.parse_args()

    print(f"\n=======================================================")
    print(f"FactForge Research Agent")
    print(f"Query: {args.query}")
    print(f"=======================================================\n")

    agent = ResearchAgent(default_sources_per_sq=args.num_sources, model=args.model)

    if args.full or args.test_re_research:
        # Full End-to-End Pipeline Execution
        print(">>> Executing Master ResearchAgent Pipeline...")
        output = agent.run(args.query, sources_per_sub_question=args.num_sources)

        print(f"\n[1] Decomposed Sub-Questions ({len(output.sub_questions)}):")
        for i, sq in enumerate(output.sub_questions, 1):
            print(f"  {i}. [{sq.sub_question_id}] {sq.question_text}")

        print(f"\n[2] Retrieved Sources ({len(output.sources)}):")
        for i, src in enumerate(output.sources, 1):
            print(f"  {i}. [{src.source_id}] {src.title}")
            print(f"      URL: {src.url}")
            print(f"      Domain: {src.domain} | Fetched: {src.fetched_at[:19]}")

        print(f"\n[3] Extracted Grounded Claims ({len(output.extracted_claims)}):")
        for i, clm in enumerate(output.extracted_claims, 1):
            print(f"  {i}. [{clm.claim_id}] (Source: {clm.source_id}, SubQ: {clm.sub_question_id})")
            print(f"      Claim: {clm.claim_text}")
            print(f"      Verbatim Quote: \"{clm.exact_quote}\"")

        # Optional Re-Research Demonstration
        if args.test_re_research and output.extracted_claims:
            target_claim = output.extracted_claims[0]
            print("\n=======================================================")
            print(">>> Simulating Self-Correction Feedback Loop (1.4 Deliverable)")
            print(f"Target Claim for Feedback: [{target_claim.claim_id}] \"{target_claim.claim_text}\"")
            print("=======================================================\n")

            # Scenario A: Contradiction
            print("[Test A] Simulating Contradiction...")
            tie_claims = agent.re_research(target_claim.claim_id, reason="contradiction")
            print(f"Result: Retrieved {len(tie_claims)} tie-breaking claims from independent sources.")
            for c in tie_claims:
                print(f"  - [{c.claim_id}] {c.claim_text}")
                print(f"    Quote: \"{c.exact_quote}\"")

            # Scenario B: Hallucination
            print("\n[Test B] Simulating Hallucination...")
            fresh_claims = agent.re_research(target_claim.claim_id, reason="hallucination")
            print(f"Result: Discarded original claim; retrieved {len(fresh_claims)} replacement claims from scratch.")
            for c in fresh_claims:
                print(f"  - [{c.claim_id}] {c.claim_text}")
                print(f"    Quote: \"{c.exact_quote}\"")

        # Export if requested
        if args.export:
            with open(args.export, "w", encoding="utf-8") as f:
                f.write(output.model_dump_json(indent=2))
            print(f"\n[+] Exported full results to: {args.export}")

    else:
        # Quick Single Sub-Question Runner
        print(">>> 1. Running Query Decomposition...")
        sub_questions = decompose_question(args.query)
        print(f"Generated {len(sub_questions)} sub-questions:")
        for i, sq in enumerate(sub_questions, 1):
            print(f"  [{i}] {sq}")

        first_sq = sub_questions[0]
        print(f"\n>>> 2. Searching & Scraping for sub-question 1: '{first_sq}'...")
        sources = search_sources(first_sq, n=args.num_sources)
        print(f"Retrieved {len(sources)} diverse sources.")

        if sources:
            first_source = sources[0]
            print(f"\n>>> 3. Extracting claims from Source 1: [{first_source.source_id}] {first_source.title}...")
            claims = extract_claims(first_source, sub_question=first_sq)
            print(f"Extracted {len(claims)} atomic claims:")
            for c in claims:
                print(f"  [{c.claim_id}] {c.claim_text}")
                print(f"       Quote: \"{c.exact_quote}\"")

    print("\n=======================================================")
    print("FactForge Research Agent Execution Finished")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
