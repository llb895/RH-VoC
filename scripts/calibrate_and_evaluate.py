#!/usr/bin/env python3
"""Offline zero-leakage calibration and out-of-sample evaluation of RH-VoC.

Input JSONL schema (one record per task for both calibration and test splits):
{
  "task_id": "math500_001",
  "dataset": "MATH-500",
  "question": "...",
  "stage1": {
    "text": "...", "answer": "...", "valid": 1, "correct": 1,
    "prompt_tokens": 140, "completion_tokens": 410, "finish_reason": "stop"
  },
  "stage3": {
    "answer": "...", "valid": 1, "correct": 1,
    "prompt_tokens": 90, "completion_tokens": 620
  },
  "prm": {  // optional when evaluating RH-VoC-PRM
    "steps_1": [0.98, 0.96], "steps_2": [0.99, 0.99],
    "prm_tokens_1": 450, "prm_tokens_2": 640
  },
  "tiebreak": {  // optional for verifier-free RH-VoC-2v1
    "answer": "...", "valid": 1, "total_tokens": 580
  }
}
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rhvoc import (
    RHVoCConfig,
    RHVoCController,
    arbitrate_stage3,
    extract_stage1_features,
    mcnemar_exact,
    verify_zero_leakage,
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_feature_matrix(records: List[Dict[str, Any]], budget_cap: int) -> np.ndarray:
    rows = []
    for rec in records:
        s1 = rec["stage1"]
        rows.append(
            extract_stage1_features(
                text=s1.get("text", ""),
                prompt_tokens=s1["prompt_tokens"],
                completion_tokens=s1["completion_tokens"],
                finish_reason=s1.get("finish_reason", "stop"),
                valid_answer=s1["valid"],
                budget_cap=budget_cap,
            )
        )
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate RH-VoC")
    parser.add_argument("--calibration-jsonl", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--save-controller", type=Path, default=None)
    parser.add_argument("--budget", type=int, default=5120)
    parser.add_argument("--cost-weight", type=float, default=0.04)
    parser.add_argument("--risk-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--fusion-rule", type=str, default="log_prod", choices=["log_prod", "min", "mean", "last"])
    parser.add_argument("--no-prm", action="store_true", help="Evaluate verifier-free 2-vs-1 fallback")
    parser.add_argument(
        "--target-escalation-rate",
        type=float,
        default=None,
        help="Optional label-free target-budget quantile transfer rate rho in (0, 1)",
    )
    args = parser.parse_args()

    cal_recs = load_jsonl(args.calibration_jsonl)
    test_recs = load_jsonl(args.test_jsonl)

    # Mandatory SHA-256 zero-leakage gate
    audit = verify_zero_leakage(
        [r.get("question", "") for r in cal_recs],
        [r.get("question", "") for r in test_recs],
    )
    if not audit.leakage_free_verified:
        raise RuntimeError(
            f"Leakage detected! exact={audit.exact_overlap_count}, normalized={audit.normalized_overlap_count}"
        )

    cfg = RHVoCConfig(
        budget_cap=args.budget,
        cost_weight_lambda=args.cost_weight,
        risk_weight_beta=args.risk_weight,
        seed=args.seed,
    )
    X_cal = build_feature_matrix(cal_recs, cfg.budget_cap)
    y_cal_err = np.array([1 - int(r["stage1"]["correct"]) for r in cal_recs], dtype=np.int32)
    c_cal_s3 = np.array(
        [int(r["stage3"]["prompt_tokens"]) + int(r["stage3"]["completion_tokens"]) for r in cal_recs],
        dtype=np.float64,
    )
    cal_ds = [str(r.get("dataset", "default")) for r in cal_recs]

    controller = RHVoCController(cfg).fit(X_cal, y_cal_err, c_cal_s3, strat_groups=cal_ds)
    if args.save_controller is not None:
        controller.save(args.save_controller)

    X_test = build_feature_matrix(test_recs, cfg.budget_cap)
    t1_arr = np.array(
        [int(r["stage1"]["prompt_tokens"]) + int(r["stage1"]["completion_tokens"]) for r in test_recs],
        dtype=np.int64,
    )
    p2_arr = np.array([int(r["stage3"]["prompt_tokens"]) for r in test_recs], dtype=np.int64)
    y_s1 = np.array([int(r["stage1"]["correct"]) for r in test_recs], dtype=np.int32)
    test_ds = [str(r.get("dataset", "default")) for r in test_recs]
    unique_ds = sorted(set(test_ds))

    if args.target_escalation_rate is not None:
        tier_map = {
            f"LabelFree_Top{int(round(100 * args.target_escalation_rate))}": controller.compute_unsupervised_target_threshold(
                X_test, args.target_escalation_rate
            )
        }
    else:
        tier_map = controller.thresholds_

    report: Dict[str, Any] = {
        "config": {
            "budget_cap": cfg.budget_cap,
            "cost_weight_lambda": cfg.cost_weight_lambda,
            "risk_weight_beta": cfg.risk_weight_beta,
            "seed": cfg.seed,
            "fusion_rule": args.fusion_rule,
            "use_prm": not args.no_prm,
        },
        "leakage_audit": {
            "calibration_count": audit.calibration_count,
            "evaluation_count": audit.evaluation_count,
            "exact_overlap_count": audit.exact_overlap_count,
            "normalized_overlap_count": audit.normalized_overlap_count,
            "leakage_free_verified": audit.leakage_free_verified,
        },
        "tiers": {},
    }

    for tier_name, tau in tier_map.items():
        escalate_mask, _, _ = controller.should_escalate_batch(X_test, t1_arr, p2_arr, threshold=tau)
        ys_out = np.zeros(len(test_recs), dtype=np.int32)
        gen_toks = np.zeros(len(test_recs), dtype=np.float64)
        prm_toks = np.zeros(len(test_recs), dtype=np.float64)
        branches: Dict[str, int] = defaultdict(int)

        for i, rec in enumerate(test_recs):
            s1 = rec["stage1"]
            s3 = rec["stage3"]
            prm = rec.get("prm") or {}
            tb = rec.get("tiebreak") or {}
            try:
                outcome = arbitrate_stage3(
                    answer_1=str(s1.get("answer", "")),
                    valid_1=bool(s1["valid"]),
                    tokens_1=int(s1["prompt_tokens"]) + int(s1["completion_tokens"]),
                    escalate=bool(escalate_mask[i]),
                    budget_cap=cfg.budget_cap,
                    answer_2=str(s3.get("answer", "")),
                    valid_2=bool(s3["valid"]),
                    tokens_2=int(s3["prompt_tokens"]) + int(s3["completion_tokens"]),
                    prm_steps_1=prm.get("steps_1"),
                    prm_steps_2=prm.get("steps_2"),
                    prm_tokens_1=int(prm.get("prm_tokens_1", 0)),
                    prm_tokens_2=int(prm.get("prm_tokens_2", 0)),
                    fusion_rule=args.fusion_rule,
                    use_prm=not args.no_prm,
                    tiebreak_answer=tb.get("answer"),
                    tiebreak_valid=bool(tb.get("valid", False)),
                    tiebreak_tokens=int(tb.get("total_tokens", 0)),
                )
            except ValueError as exc:
                task_id = rec.get("task_id", f"index_{i}")
                raise ValueError(f"Task {task_id!r}: {exc}") from exc
            ys_out[i] = int(s3["correct"]) if outcome.chosen_stage == 2 else int(s1["correct"])
            gen_toks[i] = outcome.gen_tokens
            prm_toks[i] = outcome.prm_tokens
            branches[outcome.branch] += 1

        sys_toks = gen_toks + prm_toks
        macro_acc = float(np.mean([100.0 * np.mean(ys_out[np.array(test_ds) == d]) for d in unique_ds]))
        macro_sys = float(np.mean([np.mean(sys_toks[np.array(test_ds) == d]) for d in unique_ds]))
        macro_prm = float(np.mean([np.mean(prm_toks[np.array(test_ds) == d]) for d in unique_ds]))

        report["tiers"][tier_name] = {
            "threshold": tau,
            "realized_escalation_rate_pct": round(100.0 * float(np.mean(escalate_mask)), 2),
            "macro_accuracy_pct": round(macro_acc, 4),
            "macro_sys_tokens": round(macro_sys, 2),
            "macro_prm_tokens": round(macro_prm, 2),
            "prm_invocation_rate_pct": round(100.0 * branches["prm_arbitration"] / len(test_recs), 2),
            "branch_counts": dict(branches),
            "mcnemar_vs_stage1": mcnemar_exact(ys_out, y_s1),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
