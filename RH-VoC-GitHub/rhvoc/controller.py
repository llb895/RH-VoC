"""Stage-II zero-leakage ensemble uncertainty-cost fusion and receding-horizon gate.

Implements:
- 50-bagging L2-regularized Logistic Regression (C = 0.2) for calibrated error risk
  p_hat_err(s_1) and epistemic uncertainty sigma_hat_err(s_1) (Eqs. 3 & 5).
- 50-bagging Ridge Regression (alpha = 10.0) for Stage-III continuation token cost
  C_hat_2(s_1) (Eqs. 4 & 5).
- Risk-averse Value of Computation utility VoC(s_1) (Eq. 6).
- Conjunctive receding-horizon gate with hard physical budget guard (Eq. 7, Prop. 1).
- Frozen 5-fold stratified OOF quantile synthesis (Balanced, High-Rec, Max-Acc) and
  label-free unsupervised target-budget transfer tau_tilde_rho.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import extract_stage1_features


@dataclass(frozen=True)
class RHVoCConfig:
    """Frozen default hyperparameters used across all paper evaluations."""

    budget_cap: int = 5120
    c_min: int = 128
    n_bags: int = 50
    max_samples: float = 0.8
    lr_c: float = 0.2
    ridge_alpha: float = 10.0
    cost_weight_lambda: float = 0.04
    risk_weight_beta: float = 0.25
    n_oof_folds: int = 5
    seed: int = 20261202
    tier_quantiles: Mapping[str, float] = field(
        default_factory=lambda: {
            "Balanced": 0.70,
            "High-Rec": 0.55,
            "Max-Acc": 0.40,
        }
    )


@dataclass
class Stage1State:
    """Observable Stage-I trajectory summary for a single query."""

    text: str
    answer: str
    valid: bool
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    stage3_prompt_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens) + int(self.completion_tokens)

    def remaining_budget(self, budget_cap: int) -> int:
        return max(0, int(budget_cap) - self.total_tokens)


def _bagged_proba_mean_std(bag_model: BaggingClassifier, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ensemble mean error probability and epistemic standard deviation."""
    probs = np.array([est.predict_proba(X)[:, 1] for est in bag_model.estimators_], dtype=np.float64)
    return np.mean(probs, axis=0), np.std(probs, axis=0)


class RHVoCController:
    """Offline-calibrated, strictly black-box RH-VoC Stage-II decision controller."""

    def __init__(self, config: Optional[RHVoCConfig] = None) -> None:
        self.config = config or RHVoCConfig()
        self.error_ensemble_: Optional[BaggingClassifier] = None
        self.cost_ensemble_: Optional[BaggingRegressor] = None
        self.thresholds_: Dict[str, float] = {}
        self.oof_voc_: Optional[np.ndarray] = None
        self.oof_p_err_: Optional[np.ndarray] = None
        self.oof_sigma_err_: Optional[np.ndarray] = None
        self.oof_cost_: Optional[np.ndarray] = None

    def _make_error_ensemble(self, seed_offset: int) -> BaggingClassifier:
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=self.config.lr_c, max_iter=1000)),
            ]
        )
        return BaggingClassifier(
            estimator=base,
            n_estimators=self.config.n_bags,
            max_samples=self.config.max_samples,
            random_state=self.config.seed + seed_offset,
            n_jobs=1,
        )

    def _make_cost_ensemble(self, seed_offset: int) -> BaggingRegressor:
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.config.ridge_alpha)),
            ]
        )
        return BaggingRegressor(
            estimator=base,
            n_estimators=self.config.n_bags,
            max_samples=self.config.max_samples,
            random_state=self.config.seed + seed_offset,
            n_jobs=1,
        )

    def compute_voc(
        self,
        p_err: np.ndarray,
        sigma_err: np.ndarray,
        cost_hat: np.ndarray,
        cost_weight_lambda: Optional[float] = None,
        risk_weight_beta: Optional[float] = None,
    ) -> np.ndarray:
        """Compute risk-averse Value of Computation utility (Eq. 6)."""
        lam = self.config.cost_weight_lambda if cost_weight_lambda is None else float(cost_weight_lambda)
        beta = self.config.risk_weight_beta if risk_weight_beta is None else float(risk_weight_beta)
        return p_err - lam * (cost_hat / 1000.0) - beta * sigma_err

    def fit(
        self,
        X: np.ndarray,
        y_err: np.ndarray,
        c_stage3: np.ndarray,
        strat_groups: Optional[Sequence[str]] = None,
    ) -> "RHVoCController":
        """Fit 5-fold OOF frozen thresholds and full 50-bagging ensembles strictly on D_cal."""
        X = np.asarray(X, dtype=np.float64)
        y_err = np.asarray(y_err, dtype=np.int32)
        c_stage3 = np.asarray(c_stage3, dtype=np.float64)
        n = len(X)
        if n < self.config.n_oof_folds:
            raise ValueError(f"Need at least {self.config.n_oof_folds} calibration samples, got {n}.")

        if strat_groups is not None:
            strat_labels = np.array([f"{g}_{y}" for g, y in zip(strat_groups, y_err)])
            # Fall back to y_err alone if any joint stratum has fewer samples than folds
            _, counts = np.unique(strat_labels, return_counts=True)
            if int(np.min(counts)) < self.config.n_oof_folds:
                strat_labels = y_err
        else:
            strat_labels = y_err

        skf = StratifiedKFold(
            n_splits=self.config.n_oof_folds,
            shuffle=True,
            random_state=self.config.seed,
        )
        oof_p = np.zeros(n, dtype=np.float64)
        oof_sig = np.zeros(n, dtype=np.float64)
        oof_c = np.zeros(n, dtype=np.float64)

        for tr_idx, va_idx in skf.split(X, strat_labels):
            m_err = self._make_error_ensemble(seed_offset=1).fit(X[tr_idx], y_err[tr_idx])
            m_cst = self._make_cost_ensemble(seed_offset=2).fit(X[tr_idx], c_stage3[tr_idx])
            oof_p[va_idx], oof_sig[va_idx] = _bagged_proba_mean_std(m_err, X[va_idx])
            oof_c[va_idx] = np.maximum(100.0, m_cst.predict(X[va_idx]))

        self.oof_p_err_ = oof_p
        self.oof_sigma_err_ = oof_sig
        self.oof_cost_ = oof_c
        self.oof_voc_ = self.compute_voc(oof_p, oof_sig, oof_c)
        self.thresholds_ = {
            tier: float(np.quantile(self.oof_voc_, q))
            for tier, q in self.config.tier_quantiles.items()
        }

        self.error_ensemble_ = self._make_error_ensemble(seed_offset=10).fit(X, y_err)
        self.cost_ensemble_ = self._make_cost_ensemble(seed_offset=11).fit(X, c_stage3)
        return self

    def predict_surrogates(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict (p_err, sigma_err, cost_hat, voc) for a feature matrix X."""
        if self.error_ensemble_ is None or self.cost_ensemble_ is None:
            raise RuntimeError("RHVoCController must be fitted before inference.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        p_err, sigma_err = _bagged_proba_mean_std(self.error_ensemble_, X)
        cost_hat = np.maximum(100.0, self.cost_ensemble_.predict(X))
        voc = self.compute_voc(p_err, sigma_err, cost_hat)
        return p_err, sigma_err, cost_hat, voc

    def compute_unsupervised_target_threshold(self, X_unlabeled: np.ndarray, target_escalation_rate: float) -> float:
        """Label-free unsupervised target-budget transfer threshold tau_tilde_rho = Q_{1-rho}(VoC)."""
        if not (0.0 < target_escalation_rate < 1.0):
            raise ValueError("target_escalation_rate must lie strictly in (0, 1).")
        _, _, _, voc_scores = self.predict_surrogates(X_unlabeled)
        return float(np.quantile(voc_scores, 1.0 - float(target_escalation_rate)))

    def should_escalate_batch(
        self,
        X: np.ndarray,
        stage1_total_tokens: np.ndarray,
        stage3_prompt_tokens: np.ndarray,
        threshold: float,
        budget_cap: Optional[int] = None,
        cost_weight_lambda: Optional[float] = None,
        risk_weight_beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the conjunctive receding-horizon gate u(s_1) (Eq. 7).

        Returns
        -------
        escalate:
            Boolean array indicating whether Stage-III escalation is authorized.
        voc:
            Risk-averse VoC utility values.
        completion_cap:
            Exact completion token cap ``B_rem - P_2`` available to Stage III (0 when not escalated).
        """
        B = self.config.budget_cap if budget_cap is None else int(budget_cap)
        p_err, sigma_err, cost_hat, _ = self.predict_surrogates(X)
        voc = self.compute_voc(
            p_err,
            sigma_err,
            cost_hat,
            cost_weight_lambda=cost_weight_lambda,
            risk_weight_beta=risk_weight_beta,
        )
        t1 = np.asarray(stage1_total_tokens, dtype=np.int64)
        p2 = np.asarray(stage3_prompt_tokens, dtype=np.int64)
        b_rem = B - t1
        feasible = b_rem >= (p2 + self.config.c_min)
        escalate = (voc >= float(threshold)) & feasible
        completion_cap = np.where(escalate, np.maximum(0, b_rem - p2), 0)
        return escalate, voc, completion_cap

    def gate_single(
        self,
        state: Stage1State,
        tier: str = "High-Rec",
        threshold: Optional[float] = None,
        budget_cap: Optional[int] = None,
    ) -> dict:
        """Evaluate Stage-II gate on a single observable Stage1State."""
        B = self.config.budget_cap if budget_cap is None else int(budget_cap)
        tau = self.thresholds_[tier] if threshold is None else float(threshold)
        phi = extract_stage1_features(
            text=state.text,
            prompt_tokens=state.prompt_tokens,
            completion_tokens=state.completion_tokens,
            finish_reason=state.finish_reason,
            valid_answer=state.valid,
            budget_cap=B,
        )
        p_err, sigma_err, cost_hat, voc = self.predict_surrogates(phi)
        b_rem = B - state.total_tokens
        feasible = b_rem >= (state.stage3_prompt_tokens + self.config.c_min)
        escalate = bool(voc[0] >= tau and feasible)
        return {
            "escalate": escalate,
            "feasible": bool(feasible),
            "p_err": float(p_err[0]),
            "sigma_err": float(sigma_err[0]),
            "cost_hat": float(cost_hat[0]),
            "voc": float(voc[0]),
            "threshold": tau,
            "remaining_budget": int(max(0, b_rem)),
            "stage3_completion_cap": int(max(0, b_rem - state.stage3_prompt_tokens)) if escalate else 0,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "RHVoCController":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(obj).__name__}.")
        return obj
