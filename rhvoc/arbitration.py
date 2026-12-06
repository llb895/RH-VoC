"""Stage-III heterogeneous escalation, consensus short-circuit, and conflict-triggered arbitration.

Implements the four-branch decision hierarchy in Section 3.4, Eq. (4), and Section 3.5:
1. Physical Truncation Guard (v_2 = 0 -> retain a_1, 0 PRM)
2. Invalid-Stage-I Repair Short-Circuit (v_1 = 0 and v_2 = 1 -> accept a_2, 0 PRM)
3. Consensus Short-Circuit (a_1 == a_2 -> emit a_1, 0 PRM)
4. Conflict-Triggered Arbitration (a_1 != a_2 -> single-pass PRM step-evidence fusion or 2-vs-1 fallback)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .equivalence import answers_equivalent


@dataclass
class ArbitrationResult:
    """Result of conflict-triggered arbitration between two valid conflicting candidates."""

    chosen_index: int  # 1 for Stage-I (C1), 2 for Stage-III (Direct)
    chosen_answer: str
    score_1: float
    score_2: float
    prm_tokens: int
    method: str


@dataclass
class Stage3Outcome:
    """Full execution outcome under the dual-compute physical ledger (Eq. 1)."""

    final_answer: str
    chosen_stage: int  # 1 or 2
    branch: str  # early_stop | budget_guard | truncation_guard | invalid_s1_repair | consensus_short_circuit | prm_arbitration | fallback_2v1
    gen_tokens: int
    prm_tokens: int
    prm_invoked: bool

    @property
    def sys_tokens(self) -> int:
        return self.gen_tokens + self.prm_tokens


def aggregate_step_rewards(step_probs: Sequence[float], rule: str = "log_prod") -> float:
    """Fuse per-step PRM probabilities r_j into a scalar trajectory score.

    Supported rules:
    - ``"log_prod"``: sum_j log(r_j)  (default in Eq. 4)
    - ``"min"``: min_j r_j
    - ``"mean"``: (1 / K) * sum_j r_j
    - ``"last"``: r_K
    """
    probs = [max(min(float(p), 1.0), 1e-12) for p in step_probs] if step_probs else [0.5]
    if rule == "log_prod":
        return float(sum(math.log(p) for p in probs))
    if rule == "min":
        return float(min(probs))
    if rule == "mean":
        return float(sum(probs) / len(probs))
    if rule == "last":
        return float(probs[-1])
    raise ValueError(f"Unsupported step-fusion rule: {rule!r}. Choose from log_prod, min, mean, last.")


def evaluate_2v1_fallback(
    answer_1: str,
    answer_2: str,
    answer_3: Optional[str],
    valid_3: bool,
    equiv_fn: Optional[Callable[[str, str], bool]] = None,
) -> int:
    """Verifier-free 2-vs-1 consensus tiebreaker.

    Adopts Stage-III candidate ``a_2`` if and only if the tiebreaking sample ``a_3``
    is valid and agrees exclusively with ``a_2``; otherwise retains Stage-I ``a_1``.
    """
    eq = equiv_fn or answers_equivalent
    if valid_3 and answer_3 and eq(answer_3, answer_2) and not eq(answer_3, answer_1):
        return 2
    return 1


def arbitrate_stage3(
    answer_1: str,
    valid_1: bool,
    tokens_1: int,
    escalate: bool,
    budget_cap: int = 5120,
    answer_2: Optional[str] = None,
    valid_2: bool = False,
    tokens_2: int = 0,
    prm_steps_1: Optional[Sequence[float]] = None,
    prm_steps_2: Optional[Sequence[float]] = None,
    prm_tokens_1: int = 0,
    prm_tokens_2: int = 0,
    fusion_rule: str = "log_prod",
    use_prm: bool = True,
    tiebreak_answer: Optional[str] = None,
    tiebreak_valid: bool = False,
    tiebreak_tokens: int = 0,
    equiv_fn: Optional[Callable[[str, str], bool]] = None,
) -> Stage3Outcome:
    """Execute the RH-VoC Stage-III decision hierarchy with exact dual-compute accounting."""
    eq = equiv_fn or answers_equivalent
    t1 = min(int(tokens_1), int(budget_cap))

    if not escalate:
        return Stage3Outcome(
            final_answer=answer_1,
            chosen_stage=1,
            branch="early_stop",
            gen_tokens=t1,
            prm_tokens=0,
            prm_invoked=False,
        )

    # Hard-budget physical truncation check (Section 3.5)
    if t1 + int(tokens_2) > int(budget_cap) or not valid_2:
        gen_tok = min(int(budget_cap), t1 + int(tokens_2))
        return Stage3Outcome(
            final_answer=answer_1,
            chosen_stage=1,
            branch="truncation_guard",
            gen_tokens=gen_tok,
            prm_tokens=0,
            prm_invoked=False,
        )

    gen_tok = t1 + int(tokens_2)
    a2 = answer_2 or ""

    # Branch 2: Invalid-Stage-I Repair Short-Circuit (0 PRM)
    if not valid_1 and valid_2:
        return Stage3Outcome(
            final_answer=a2,
            chosen_stage=2,
            branch="invalid_s1_repair",
            gen_tokens=gen_tok,
            prm_tokens=0,
            prm_invoked=False,
        )

    # Branch 3: Inter-Policy Consensus Short-Circuit (0 PRM)
    if valid_1 and valid_2 and eq(answer_1, a2):
        return Stage3Outcome(
            final_answer=answer_1,
            chosen_stage=1,
            branch="consensus_short_circuit",
            gen_tokens=gen_tok,
            prm_tokens=0,
            prm_invoked=False,
        )

    # Branch 4: Conflict-Triggered Arbitration (a_1 != a_2, both valid)
    if use_prm:
        if prm_steps_1 is None or prm_steps_2 is None or len(prm_steps_1) == 0 or len(prm_steps_2) == 0:
            raise ValueError(
                "Conflict-triggered PRM arbitration requires non-empty prm_steps_1 and prm_steps_2. "
                "Score conflicting candidate pairs with a PRM first or pass use_prm=False for 2-vs-1 fallback."
            )
        pt1, pt2 = int(prm_tokens_1), int(prm_tokens_2)
        if pt1 <= 0 or pt2 <= 0:
            raise ValueError(
                "Conflict-triggered PRM arbitration requires positive prm_tokens_1 and prm_tokens_2 "
                f"for accurate combined token accounting (got prm_tokens_1={pt1}, prm_tokens_2={pt2})."
            )
        s1 = aggregate_step_rewards(prm_steps_1, rule=fusion_rule)
        s2 = aggregate_step_rewards(prm_steps_2, rule=fusion_rule)
        chosen = 2 if s2 > s1 else 1
        return Stage3Outcome(
            final_answer=a2 if chosen == 2 else answer_1,
            chosen_stage=chosen,
            branch="prm_arbitration",
            gen_tokens=gen_tok,
            prm_tokens=pt1 + pt2,
            prm_invoked=True,
        )

    # Verifier-free 2-vs-1 fallback (only if remaining physical budget accommodates pi_3)
    if tiebreak_answer is not None and (gen_tok + int(tiebreak_tokens) <= int(budget_cap)):
        chosen = evaluate_2v1_fallback(answer_1, a2, tiebreak_answer, tiebreak_valid, equiv_fn=eq)
        return Stage3Outcome(
            final_answer=a2 if chosen == 2 else answer_1,
            chosen_stage=chosen,
            branch="fallback_2v1",
            gen_tokens=gen_tok + int(tiebreak_tokens),
            prm_tokens=0,
            prm_invoked=False,
        )

    return Stage3Outcome(
        final_answer=answer_1,
        chosen_stage=1,
        branch="budget_guard",
        gen_tokens=gen_tok,
        prm_tokens=0,
        prm_invoked=False,
    )
