#!/usr/bin/env python3
"""Helper to export compact per-item calibration/test JSONL files from raw rollout logs.

Converts raw Stage-I (C1), Stage-III (Direct), and PRM scoring logs into the exact per-item
JSONL schema expected by ``scripts/calibrate_and_evaluate.py`` so independent evaluators can
re-run end-to-end calibration, gating, and arbitration on CPU without re-running LLM decoding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            mapping[str(row["task_id"])] = row
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact per-item JSONL for calibrate_and_evaluate.py")
    parser.add_argument("--stage1-jsonl", type=Path, required=True, help="Raw Stage-I (C1) rollout JSONL")
    parser.add_argument("--stage3-jsonl", type=Path, required=True, help="Raw Stage-III (Direct) rollout JSONL")
    parser.add_argument("--prm-jsonl", type=Path, default=None, help="Optional PRM step-score JSONL")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Compact output JSONL path")
    args = parser.parse_args()

    s1_map = load_jsonl_map(args.stage1_jsonl)
    s3_map = load_jsonl_map(args.stage3_jsonl)
    prm_map = load_jsonl_map(args.prm_jsonl) if args.prm_jsonl else {}

    common_ids = sorted(set(s1_map.keys()) & set(s3_map.keys()))
    rows: List[Dict[str, Any]] = []
    for tid in common_ids:
        r1 = s1_map[tid]
        r3 = s3_map[tid]
        rec: Dict[str, Any] = {
            "task_id": tid,
            "dataset": str(r1.get("dataset", r3.get("dataset", "unknown"))),
            "question": str(r1.get("question", "")),
            "stage1": {
                "text": str(r1.get("text", "")),
                "answer": str(r1.get("answer", r1.get("prediction", ""))),
                "valid": int(bool(r1.get("valid", False))),
                "correct": int(bool(r1.get("correct", False))),
                "prompt_tokens": int(r1["prompt_tokens"]),
                "completion_tokens": int(r1["completion_tokens"]),
                "finish_reason": str(r1.get("finish_reason", "stop")),
            },
            "stage3": {
                "answer": str(r3.get("answer", r3.get("prediction", ""))),
                "valid": int(bool(r3.get("valid", False))),
                "correct": int(bool(r3.get("correct", False))),
                "prompt_tokens": int(r3["prompt_tokens"]),
                "completion_tokens": int(r3["completion_tokens"]),
            },
        }
        if tid in prm_map:
            rp = prm_map[tid]
            rec["prm"] = {
                "steps_1": list(rp["steps_1"]),
                "steps_2": list(rp["steps_2"]),
                "prm_tokens_1": int(rp["prm_tokens_1"]),
                "prm_tokens_2": int(rp["prm_tokens_2"]),
            }
        rows.append(rec)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Exported {len(rows)} aligned tasks to {args.output_jsonl}")


if __name__ == "__main__":
    main()
