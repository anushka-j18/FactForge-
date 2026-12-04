from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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
        default=DEFAULT_INPUT,
        help=f"Path to research output JSON (default: {DEFAULT_INPUT})",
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


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    pipeline = FactForgePipeline.from_config(
        model_name=args.model,
        use_mock=args.mock,
        load_in_4bit=args.load_in_4bit,
        similarity_threshold=args.similarity_threshold,
    )
    report = pipeline.run(args.input)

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
