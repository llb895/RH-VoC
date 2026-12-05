"""Statistical testing utilities: exact paired McNemar, Holm-Bonferroni, and paired bootstrap."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(y_method: Sequence[int], y_baseline: Sequence[int]) -> dict:
    """Exact two-sided paired McNemar test on binary correctness indicators."""
    ym = np.asarray(y_method, dtype=np.int32)
    yb = np.asarray(y_baseline, dtype=np.int32)
    if ym.shape != yb.shape:
        raise ValueError(f"Shape mismatch: {ym.shape} vs {yb.shape}")
    wins = int(np.sum((ym == 1) & (yb == 0)))
    losses = int(np.sum((ym == 0) & (yb == 1)))
    discordant = wins + losses
    p_value = float(binomtest(min(wins, losses), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "discordant": discordant,
        "p_value": p_value,
    }


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    """Compute step-down Holm-Bonferroni family-wise error-rate adjusted p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def paired_bootstrap_ci(
    y_method: Sequence[int],
    y_baseline: Sequence[int],
    datasets: Sequence[str],
    n_bootstrap: int = 10000,
    seed: int = 2026120201,
) -> Tuple[float, float, float]:
    """Stratified paired bootstrap 95% CI for equal-weight macro accuracy delta (in pp)."""
    ym = np.asarray(y_method, dtype=np.float64)
    yb = np.asarray(y_baseline, dtype=np.float64)
    ds = np.asarray(datasets)
    unique_ds = sorted(set(ds.tolist()))
    idx_by_ds = [np.where(ds == d)[0] for d in unique_ds]

    point_delta = float(
        np.mean([100.0 * (np.mean(ym[idx]) - np.mean(yb[idx])) for idx in idx_by_ds])
    )
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        ds_deltas = []
        for idx in idx_by_ds:
            sample = rng.choice(idx, size=len(idx), replace=True)
            ds_deltas.append(100.0 * (np.mean(ym[sample]) - np.mean(yb[sample])))
        boot[b] = float(np.mean(ds_deltas))

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point_delta, float(lo), float(hi)
