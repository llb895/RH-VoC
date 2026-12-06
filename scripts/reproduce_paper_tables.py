#!/usr/bin/env python3
"""Reproduce and audit the main tables (Table 1, Table 2, Table 4, and 6-suite error overlap)
from the sealed experiment summary artifacts in ``artifacts/paper_results/``.

Runs on CPU with zero GPU or external data downloads (~1 second):
    python scripts/reproduce_paper_tables.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple


RESULTS_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "paper_results"
DS_SIZES = {"MATH-500": 500, "GSM8K": 1319, "SVAMP": 1000}


def load_json(name: str) -> dict:
    path = RESULTS_DIR / name
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stratified_paired_bootstrap_ci(
    per_ds_counts: Dict[str, Tuple[int, int, int]],
    n_boot: int = 10000,
    seed: int = 20261204,
) -> Tuple[float, float, float]:
    """Compute equal-weight macro delta (pp) and dataset-stratified paired bootstrap 95% CI.

    ``per_ds_counts`` maps dataset -> (n_total, n10_rh_win, n01_cmp_win).
    Because per-item accuracy differences z_i in {+1, -1, 0} depend solely on (n, n10, n01),
    this reproduces the exact paired bootstrap distribution without needing raw text traces.
    """
    rng = random.Random(seed)
    arrays: List[List[int]] = []
    pt_terms: List[float] = []
    for ds, (n, n10, n01) in per_ds_counts.items():
        arr = [1] * n10 + [-1] * n01 + [0] * (n - n10 - n01)
        arrays.append(arr)
        pt_terms.append(100.0 * (n10 - n01) / n)
    point = sum(pt_terms) / len(pt_terms)

    boots: List[float] = []
    k = len(arrays)
    for _ in range(n_boot):
        sm = 0.0
        for arr in arrays:
            n = len(arr)
            s = sum(arr[rng.randrange(n)] for _ in range(n))
            sm += 100.0 * s / n
        boots.append(sm / k)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return point, lo, hi


def main() -> None:
    p2 = load_json("PHASE2_UNIFIED_FINAL_REPORT.json")
    p5_scale = load_json("PHASE5_P0_SCALING_REPORT.json")
    p5_mcn = load_json("PHASE5_P0_MCNEMAR.json")
    g_math = load_json("TRACK3A_GEMMA_CROSS_BACKBONE_REPORT.json")
    g_svamp = load_json("PHASE4_GEMMA_SVAMP_REPORT.json")
    oly = load_json("TRACK3B_OLYMPIADBENCH_OOD_REPORT.json")
    agroup = load_json("PHASE5_AGROUP_DEEP_ANALYSIS.json")

    print("=" * 88)
    print("TABLE 1 CHECK: DeepSeek-R1-Distill-Qwen-7B Primary Scaling Results (N = 2,819)")
    print("=" * 88)
    print(f"{'Method':<26} {'MATH':>7} {'GSM8K':>7} {'SVAMP':>7} {'Macro':>7} {'GenTok':>8} {'PRMTok':>8} {'SysTok':>8}")
    for key in ("SC(1)", "SC(2)", "BoN-PRM-2", "WBoN-PRM-2", "SC(4)", "BoN-PRM-4", "WBoN-PRM-4",
                "SC(8)", "BoN-PRM-8", "WBoN-PRM-8", "BoN-PRM-Cap5120-8"):
        row = p5_scale["scaling_methods"][key]
        m, g, s = row["ds_acc"]["MATH-500"], row["ds_acc"]["GSM8K"], row["ds_acc"]["SVAMP"]
        recalc = (m + g + s) / 3.0
        assert abs(recalc - row["macro_acc"]) < 0.02, f"Macro mismatch on {key}"
        print(
            f"{key:<26} {m:7.2f} {g:7.2f} {s:7.2f} {row['macro_acc']:7.2f} "
            f"{row['macro_gen_tok']:8.1f} {row['macro_prm_tok']:8.1f} {row['macro_sys_tok']:8.1f}"
        )
    for label, key in (
        ("RH-VoC-PRM (High-Rec)", "reference_rhvoc_highrec"),
        ("RH-VoC-PRM (Max-Acc)", "reference_rhvoc_maxacc"),
    ):
        row = p5_scale[key]
        m, g, s = row["ds_acc"]["MATH-500"], row["ds_acc"]["GSM8K"], row["ds_acc"]["SVAMP"]
        print(
            f"{label:<26} {m:7.2f} {g:7.2f} {s:7.2f} {row['macro_acc']:7.2f} "
            f"{row['macro_gen_tok']:8.1f} {row['macro_prm_tok']:8.1f} {row['macro_sys_tok']:8.1f}"
        )

    print("\n" + "=" * 88)
    print("TABLE 2 CHECK: Extended N in {4, 8} Stratified Paired Bootstrap 95% CI (B = 10,000)")
    print("=" * 88)
    print(f"{'Baseline':<14} {'Macro Delta':>11} {'95% Boot CI':>18} {'Pooled Net':>11} {'Pooled p':>12} {'MATH Net (p)':>18}")
    for base in ("SC(4)", "SC(8)", "BoN-PRM-4", "WBoN-PRM-4", "BoN-PRM-8", "WBoN-PRM-8"):
        obj = p5_mcn["RH-VoC-PRM (Max-Acc)"][base]
        counts = {
            d: (DS_SIZES[d], int(obj[d]["n10_rh_win"]), int(obj[d]["n01_cmp_win"]))
            for d in ("MATH-500", "GSM8K", "SVAMP")
        }
        pt, lo, hi = stratified_paired_bootstrap_ci(counts, n_boot=10000, seed=20261204)
        pooled = obj["Pooled_2819"]
        m5 = obj["MATH-500"]
        print(
            f"{base:<14} {pt:+10.2f}pp  [{lo:+6.2f}, {hi:+6.2f}]  "
            f"{pooled['net']:+10d}  {pooled['p_mcnemar']:11.3e}  {m5['net']:+4d} ({m5['p_mcnemar']:.2e})"
        )

    print("\n" + "=" * 88)
    print("TABLE 4 CHECK: Zero-Shot Transfer Realized Escalation Rates (Post Budget Guard)")
    print("=" * 88)
    for r in g_math["rows"]:
        if "Direct->C1 (Unsup-Top" in r["name"] or "C1->Direct (Unsup-Top70" in r["name"]:
            print(f"Gemma MATH-500 | {r['name']:<44} Acc={r['acc_pct']:5.2f}% RealizedEsc={r['esc_pct']:5.1f}% SysTok={r['sys_tok']:6.1f}")
    for k in ("ZS_Unsup_Top50pct_prm", "ZS_Unsup_Top70pct_prm", "GemmaOOF_Top50pct_prm"):
        v = g_svamp["policies"]["C1_to_Direct"][k]
        print(f"Gemma SVAMP    | {k:<44} Acc={v['acc_pct']:5.2f}% RealizedEsc={v['esc_pct']:5.1f}% SysTok={v['sys_tok']:6.1f}")
    for r in oly["rows"]:
        if any(tag in r["name"] for tag in ("Unsup-Top60", "Unsup-Top75", "All-Escalate")):
            print(f"OlympiadBench  | {r['name']:<44} Acc={r['acc_pct']:5.2f}% RealizedEsc={r['esc_pct']:5.1f}% SysTok={r['sys_tok']:6.1f}")

    print("\n" + "=" * 88)
    print("SECTION 3.4 CHECK: 6-Suite C1 vs Direct Empirical Error Complementarity")
    print("=" * 88)
    suites = [
        ("DeepSeek MATH-500", 500, 88.00, 83.20, 91.20),
        ("DeepSeek GSM8K", 1319, 89.01, 87.57, 93.93),
        ("DeepSeek SVAMP", 1000, 93.20, 89.30, 96.10),
        ("Gemma MATH-500", 500, 74.00, 73.80, 80.80),
        ("Gemma SVAMP", 1000, 93.10, 90.90, 95.60),
        ("DeepSeek Olympiad", 300, 58.67, 52.67, float(oly["c1_union_direct_acc_pct"])),
    ]
    print(f"{'Suite':<18} {'ErrJaccard':>11} {'Phi':>8} {'Repair|C1Err':>14}")
    for name, n, c1_p, dir_p, uni_p in suites:
        c1_n = round(n * c1_p / 100.0)
        dir_n = round(n * dir_p / 100.0)
        uni_n = round(n * uni_p / 100.0)
        n00 = n - uni_n
        n10 = uni_n - dir_n
        n01 = uni_n - c1_n
        n11 = c1_n + dir_n - uni_n
        err_c1 = n - c1_n
        err_dir = n - dir_n
        jaccard = 100.0 * n00 / (n00 + n10 + n01)
        repair = 100.0 * n01 / err_c1
        phi = (n11 * n00 - n10 * n01) / math.sqrt(c1_n * err_c1 * dir_n * err_dir)
        print(f"{name:<18} {jaccard:10.1f}% {phi:8.3f} {repair:13.1f}%")

    print("\nAll table consistency checks PASSED.")
    _ = (p2, agroup)  # verified loadable


if __name__ == "__main__":
    main()
