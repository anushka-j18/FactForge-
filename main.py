from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.orchestration import OrchestrationRunResult
from src.pipeline import FactForgePipeline


DEFAULT_INPUT = Path(__file__).resolve().parent / "test_data" / "sample_postgres_mongo.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the FactForge claim verification pipeline on research agent output."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help=f"Path to research output JSON (default when --query is omitted: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Natural-language question to run end-to-end (ResearchAgent -> Verification -> Orchestration).",
    )
    parser.add_argument(
        "--sources-per-subquestion",
        type=int,
        default=None,
        help="Number of sources to retrieve per sub-question when --query is set.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the full JSON verification report.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Hugging Face model ID for QwenModel "
            "(defaults to Qwen/Qwen2.5-7B-Instruct on CUDA, "
            "or Qwen/Qwen2.5-0.5B-Instruct on CPU; ignored when --mock is set)."
        ),
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with the offline heuristic mock entailment model (still runs real data validation and MiniLM source filtering).",
    )
    parser.add_argument(
        "--4bit",
        dest="load_in_4bit",
        action="store_true",
        default=None,
        help="Force 4-bit BitsAndBytes quantization (requires CUDA GPU).",
    )
    parser.add_argument(
        "--no-4bit",
        dest="load_in_4bit",
        action="store_false",
        help="Disable 4-bit quantization (use float32 on CPU / float16 on CUDA).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.90,
        help="Cosine similarity threshold for filtering duplicate sources (default: 0.90).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="print_json",
        help="Print the full report as JSON to stdout.",
    )
    parser.add_argument(
        "--orchestrate",
        action="store_true",
        help="Run the Track 3 orchestrated workflow (state machine, retries, confidence scoring, synthesis).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        choices=[0, 1, 2],
        help="Maximum retries per claim when --orchestrate is set (0, 1, or 2; default: 2).",
    )
    parser.add_argument(
        "--no-synthesis",
        action="store_true",
        help="Disable report synthesis when --orchestrate is set.",
    )
    return parser


def print_summary(report: Dict[str, Any]) -> None:
    print("=" * 64)
    print(f"FactForge Verification Pipeline ({report['mode']} mode)")
    print("=" * 64)
    print(f"Query : {report.get('original_query', '')}")
    print(f"Status: {report['status']}")

    validation = report["validation"]
    print(
        f"Validation: {'PASSED' if validation['is_valid'] else 'FAILED'} "
        f"(errors={validation['summary'].get('total_errors', len(validation['errors']))}, "
        f"warnings={validation['summary'].get('total_warnings', len(validation['warnings']))})"
    )

    if not validation["is_valid"]:
        for err in validation["errors"]:
            print(f"  [ERROR] {err}")
        return

    print(
        f"Sources   : {report['independent_sources_count']}/{report['total_sources']} "
        f"independent {report['independent_source_ids']}"
    )
    print("-" * 64)

    for claim in report["claims"]:
        print(f"[{claim['claim_id']}] ({claim['verification_status'].upper()}) {claim['claim_text']}")
        print(
            f"   support={claim['supporting_sources']} | "
            f"contradict={claim['contradicting_sources']} | "
            f"unrelated={claim['unrelated_sources']}"
        )
        for err in claim.get("evaluation_errors", []):
            print(f"   [warn] {err.get('source_id')}: {err.get('error')}")

    if report["retry_queue"]:
        print("-" * 64)
        print(f"Retry Queue ({len(report['retry_queue'])} item(s)):")
        for item in report["retry_queue"]:
            print(
                f"  - {item['claim_id']} [{item['reason']}]: {item['description']} "
                f"(supporting={item['supporting_sources']}, contradicting={item['contradicting_sources']})"
            )

    summary = report["summary"]
    print("-" * 64)
    print(
        "Summary: "
        f"total={summary['total_claims']}, "
        f"supported={summary['supported']}, "
        f"partially_supported={summary['partially_supported']}, "
        f"contradicted={summary['contradicted']}, "
        f"unsupported={summary['unsupported']}, "
        f"retries={summary['retry_queue_count']}"
    )


def print_orchestrated_summary(result: OrchestrationRunResult) -> None:
    print("=" * 64)
    print(f"FactForge Orchestrated Verification ({result.mode} mode)")
    print("=" * 64)
    summary = result.summary
    print(f"Query : {result.original_query}")
    print(f"Status: {result.status}")
    print(
        "Execution & Resolution: "
        f"pipeline_completed={summary.get('pipeline_completed', result.status == 'completed')}, "
        f"resolution_status={summary.get('resolution_status', 'unknown')}, "
        f"verification_succeeded={summary.get('verification_succeeded', False)}, "
        f"unresolved_contradictions={summary.get('has_unresolved_contradictions', False)}, "
        f"exhausted_retries={summary.get('has_exhausted_retries', False)}"
    )

    validation = result.validation
    val_summary = validation.get("summary", {})
    print(
        f"Validation: {'PASSED' if validation.get('is_valid') else 'FAILED'} "
        f"(errors={val_summary.get('total_errors', len(validation.get('errors', [])))}, "
        f"warnings={val_summary.get('total_warnings', len(validation.get('warnings', [])))})"
    )

    if not validation.get("is_valid"):
        for warn in validation.get("warnings", []):
            print(f"  [WARN] {warn}")
        for err in validation.get("errors", []):
            print(f"  [ERROR] {err}")
        if result.synthesized_report is not None:
            print("-" * 64)
            print(f"Executive Summary: {result.synthesized_report.executive_summary}")
        return

    print(
        f"Sources   : {result.independent_sources_count}/{result.total_sources} "
        f"independent {result.independent_source_ids}"
    )
    print("-" * 64)

    for claim in result.claims:
        print(
            f"[{claim.claim_id}] ({claim.effective_status.upper()} | "
            f"state={claim.final_state.value} | "
            f"confidence={claim.confidence.score:.2f} {claim.confidence.label} | "
            f"retries={claim.dispatched_retries}) {claim.claim_text}"
        )
        print(
            f"   support={claim.supporting_sources} | "
            f"contradict={claim.contradicting_sources} | "
            f"unrelated={claim.unrelated_sources}"
        )
        for err in claim.evaluation_errors:
            print(f"   [warn] {err.get('source_id')}: {err.get('error')}")

    if result.unresolved_retry_queue:
        print("-" * 64)
        print(f"Unresolved Conflicts / Retries ({len(result.unresolved_retry_queue)} item(s)):")
        for item in result.unresolved_retry_queue:
            print(
                f"  - {item['claim_id']} [{item['reason']} / {item.get('exhaustion_reason')}]: "
                f"{item['description']}"
            )

    if result.synthesized_report is not None:
        print("-" * 64)
        print(
            f"Executive Summary ({result.synthesized_report.synthesis_mode} synthesis, "
            f"overall={result.synthesized_report.overall_confidence:.2f} "
            f"{result.synthesized_report.overall_confidence_label}):"
        )
        print(f"  {result.synthesized_report.executive_summary}")
        if result.synthesized_report.unresolved_conflicts:
            print("  Unresolved Conflicts:")
            for conflict in result.synthesized_report.unresolved_conflicts:
                print(f"    * {conflict}")

    summary = result.summary
    print("-" * 64)
    print(
        "Summary: "
        f"total={summary.get('total_claims', 0)}, "
        f"supported={summary.get('supported', 0)}, "
        f"partially_supported={summary.get('partially_supported', 0)}, "
        f"contradicted={summary.get('contradicted', 0)}, "
        f"unsupported={summary.get('unsupported', 0)}, "
        f"failed={summary.get('failed', 0)}, "
        f"retries={summary.get('total_dispatched_retries', 0)}, "
        f"transitions={summary.get('transition_count', len(result.transition_log))}"
    )


def _emit_orchestrated_output(
    orchestrated: OrchestrationRunResult,
    args: argparse.Namespace,
) -> int:
    payload = orchestrated.model_dump(mode="json")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.print_json:
        print(json.dumps(payload, indent=2))
    else:
        print_orchestrated_summary(orchestrated)

    return 0 if orchestrated.status == "completed" else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.query is not None and args.input is not None:
        parser.error("Cannot specify both --query and --input.")

    if args.sources_per_subquestion is not None and args.sources_per_subquestion < 1:
        parser.error("--sources-per-subquestion must be at least 1.")

    pipeline = FactForgePipeline.from_config(
        model_name=args.model,
        use_mock=args.mock,
        load_in_4bit=args.load_in_4bit,
        similarity_threshold=args.similarity_threshold,
    )

    if args.query is not None:
        if not args.query.strip():
            parser.error("--query cannot be empty.")
        orchestrated = pipeline.run_from_query(
            args.query,
            sources_per_sub_question=args.sources_per_subquestion,
            max_retries=args.max_retries,
            synthesize=not args.no_synthesis,
            use_mock=args.mock,
        )
        return _emit_orchestrated_output(orchestrated, args)

    input_path = args.input if args.input is not None else DEFAULT_INPUT

    if args.orchestrate:
        orchestrated = pipeline.run_orchestrated(
            input_path,
            max_retries=args.max_retries,
            synthesize=not args.no_synthesis,
        )
        return _emit_orchestrated_output(orchestrated, args)

    report = pipeline.run(input_path)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.print_json:
        print(json.dumps(report, indent=2))
    else:
        print_summary(report)

    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
