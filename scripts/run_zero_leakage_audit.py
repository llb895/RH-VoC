#!/usr/bin/env python3
"""Verify exact and whitespace/case-normalized SHA-256 zero overlap between calibration and test sets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rhvoc.leakage_audit import verify_zero_leakage


def load_questions(jsonl_path: Path, key: str = "question") -> list[str]:
    questions: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                questions.append(str(row[key]))
    return questions


def main() -> None:
    parser = argparse.ArgumentParser(description="RH-VoC SHA-256 zero-leakage auditor")
    parser.add_argument("--calibration-jsonl", type=Path, required=True, help="Calibration JSONL file")
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        nargs="+",
        required=True,
        help="One or more evaluation JSONL files",
    )
    parser.add_argument("--question-key", type=str, default="question", help="JSON field containing problem text")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save audit JSON")
    args = parser.parse_args()

    cal_q = load_questions(args.calibration_jsonl, key=args.question_key)
    eval_q: list[str] = []
    for tp in args.test_jsonl:
        eval_q.extend(load_questions(tp, key=args.question_key))

    result = verify_zero_leakage(cal_q, eval_q)
    payload = {
        "calibration_count": result.calibration_count,
        "evaluation_count": result.evaluation_count,
        "exact_overlap_count": result.exact_overlap_count,
        "normalized_overlap_count": result.normalized_overlap_count,
        "leakage_free_verified": result.leakage_free_verified,
        "overlapping_indices": result.overlapping_indices,
    }
    print(json.dumps(payload, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not result.leakage_free_verified:
        sys.exit(1)


if __name__ == "__main__":
    main()
