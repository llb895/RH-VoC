#!/usr/bin/env python3
"""Self-contained CPU-only quickstart demonstrating the complete RH-VoC three-stage fusion loop.

Requires no GPU or model downloads. Demonstrates:
1. SHA-256 zero-leakage disjointness check;
2. Stage-I 10-D black-box behavioral feature extraction;
3. Stage-II 50-bagging L2-LR + Ridge calibration, OOF quantile freezing, and gating latency;
4. Stage-III consensus short-circuiting and conflict-triggered PRM arbitration;
5. Verification of Proposition 1 (hard-budget feasibility & monotonicity) and PRM compression.
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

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


def synthesize_rollouts(n: int, prefix: str, seed: int, budget_cap: int = 5120) -> list[dict]:
    """Generate realistic synthetic Stage-I / Stage-III rollouts for CPU smoke verification."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        hard = bool(rng.random() < 0.25)
        comp_1 = int(rng.integers(1400, 4400) if hard else rng.integers(250, 950))
        prompt_1 = 120
        truncated_1 = (prompt_1 + comp_1) >= budget_cap
        finish_1 = "length" if truncated_1 else "stop"
        valid_1 = not truncated_1
        hedges = "wait, let me recheck, alternatively " * (4 if hard else 0)
        text_1 = f"<think>{hedges}Step 1...\n\nStep 2...</think>\nFinal: \\boxed{{42}}" if valid_1 else f"<think>{hedges}..."

        s1_correct = int(valid_1 and (rng.random() < (0.55 if hard else 0.96)))
        a1 = "42" if s1_correct else ("17" if valid_1 else "")

        prompt_2 = 90
        comp_2 = int(rng.integers(900, 2600) if hard else rng.integers(300, 850))
        s2_correct = int(rng.random() < (0.78 if hard else 0.95))
        a2 = "42" if s2_correct else ("17" if rng.random() < 0.35 else "99")

        records.append(
            {
                "question": f"{prefix}_problem_{i}: Solve for x when 2x + {i} = {84 + i}.",
                "dataset": "MATH-500" if hard else "GSM8K",
                "s1_text": text_1,
                "s1_prompt": prompt_1,
                "s1_comp": comp_1,
                "s1_finish": finish_1,
                "s1_valid": valid_1,
                "s1_ans": a1,
                "s1_correct": s1_correct,
                "s2_prompt": prompt_2,
                "s2_comp": comp_2,
                "s2_valid": True,
                "s2_ans": a2,
                "s2_correct": s2_correct,
                "prm_steps_1": [0.97, 0.95, 0.98] if s1_correct else [0.92, 0.08, 0.41],
                "prm_steps_2": [0.98, 0.96, 0.99] if s2_correct else [0.89, 0.11, 0.35],
            }
        )
    return records


def main() -> None:
    cfg = RHVoCConfig(budget_cap=5120, seed=20261202)
    cal = synthesize_rollouts(300, prefix="cal", seed=101, budget_cap=cfg.budget_cap)
    test = synthesize_rollouts(400, prefix="test", seed=202, budget_cap=cfg.budget_cap)

    audit = verify_zero_leakage([r["question"] for r in cal], [r["question"] for r in test])
    assert audit.leakage_free_verified, "Unexpected overlap in synthetic demo"
    print(f"[1/4] SHA-256 Zero-Leakage Audit: PASSED (exact={audit.exact_overlap_count}, norm={audit.normalized_overlap_count})")

    X_cal = np.vstack(
        [
            extract_stage1_features(r["s1_text"], r["s1_prompt"], r["s1_comp"], r["s1_finish"], r["s1_valid"], cfg.budget_cap)
            for r in cal
        ]
    )
    y_cal_err = np.array([1 - r["s1_correct"] for r in cal], dtype=np.int32)
    c_cal_s3 = np.array([r["s2_prompt"] + r["s2_comp"] for r in cal], dtype=np.float64)

    controller = RHVoCController(cfg).fit(X_cal, y_cal_err, c_cal_s3, strat_groups=[r["dataset"] for r in cal])
    print(f"[2/4] Calibrated 50-bagging ensembles. Frozen OOF thresholds: { {k: round(v, 4) for k, v in controller.thresholds_.items()} }")

    X_test = np.vstack(
        [
            extract_stage1_features(r["s1_text"], r["s1_prompt"], r["s1_comp"], r["s1_finish"], r["s1_valid"], cfg.budget_cap)
            for r in test
        ]
    )
    t1 = np.array([r["s1_prompt"] + r["s1_comp"] for r in test], dtype=np.int64)
    p2 = np.array([r["s2_prompt"] for r in test], dtype=np.int64)

    t0 = time.perf_counter()
    esc_hr, _, _ = controller.should_escalate_batch(X_test, t1, p2, threshold=controller.thresholds_["High-Rec"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(test)
    print(f"[3/4] Vectorized CPU Stage-II gating latency: {elapsed_ms:.3f} ms/query")

    y_s1 = np.array([r["s1_correct"] for r in test], dtype=np.int32)
    y_rh = np.zeros(len(test), dtype=np.int32)
    branches = Counter()
    max_gen_tok = 0
    for i, r in enumerate(test):
        out = arbitrate_stage3(
            answer_1=r["s1_ans"],
            valid_1=r["s1_valid"],
            tokens_1=r["s1_prompt"] + r["s1_comp"],
            escalate=bool(esc_hr[i]),
            budget_cap=cfg.budget_cap,
            answer_2=r["s2_ans"],
            valid_2=r["s2_valid"],
            tokens_2=r["s2_prompt"] + r["s2_comp"],
            prm_steps_1=r["prm_steps_1"],
            prm_steps_2=r["prm_steps_2"],
            prm_tokens_1=r["s1_comp"],
            prm_tokens_2=r["s2_comp"],
            fusion_rule="log_prod",
            use_prm=True,
        )
        y_rh[i] = r["s2_correct"] if out.chosen_stage == 2 else r["s1_correct"]
        branches[out.branch] += 1
        max_gen_tok = max(max_gen_tok, out.gen_tokens)

    assert max_gen_tok <= cfg.budget_cap, f"Proposition 1 violated: {max_gen_tok} > {cfg.budget_cap}"
    mc = mcnemar_exact(y_rh, y_s1)
    prm_pct = 100.0 * branches["prm_arbitration"] / len(test)
    print(
        f"[4/4] High-Rec Demo Results: Stage-I={100*y_s1.mean():.2f}% -> RH-VoC={100*y_rh.mean():.2f}% "
        f"(net={mc['net']:+d}, p={mc['p_value']:.3e}) | PRM invoked={prm_pct:.1f}% | "
        f"max GenTok={max_gen_tok} <= B={cfg.budget_cap}"
    )
    print(f"      Routing branches: {dict(branches)}")


if __name__ == "__main__":
    main()
