"""Strictly black-box 10-dimensional Stage-I behavioral feature fusion (Eq. 2).

All ten indicators are extracted deterministically from plain output text and
standard API token counts, requiring zero access to token log-probabilities,
logits, hidden states, or internal serving states.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

HEDGE_WORDS: tuple[str, ...] = (
    "wait",
    "actually",
    "however",
    "mistake",
    "wrong",
    "sorry",
    "let me",
    "re-check",
    "recheck",
    "alternatively",
    "hold on",
    "hmm",
    "oops",
    "double check",
    "check again",
    "but ",
)

FEATURE_NAMES: tuple[str, ...] = (
    "log1p_completion_tokens",
    "budget_fraction",
    "finish_stop",
    "valid_answer",
    "think_tag_closed",
    "log1p_visible_chars",
    "boxed_count_capped5",
    "log1p_hedge_count",
    "hedge_density_per_100tok",
    "log1p_lines",
)

STOP_REASONS = frozenset({"stop", "ok", "natural_stop"})


def extract_stage1_features(
    text: str,
    prompt_tokens: int | float,
    completion_tokens: int | float,
    finish_reason: str,
    valid_answer: int | bool,
    budget_cap: int | float = 5120,
    hedge_words: Sequence[str] = HEDGE_WORDS,
) -> np.ndarray:
    """Extract the 10-D strictly black-box behavioral state vector phi(s_1) in R^10.

    Parameters
    ----------
    text:
        Raw Stage-I completion string returned by the LLM.
    prompt_tokens:
        Prompt token count P_1.
    completion_tokens:
        Completion token count C_1.
    finish_reason:
        API termination reason (e.g., ``"stop"`` vs ``"length"``).
    valid_answer:
        Indicator v_1 in {0, 1} denoting whether a parseable final answer was extracted.
    budget_cap:
        Hard physical generation token budget B (default 5,120).
    hedge_words:
        Lexicon of hedging / backtracking cues.

    Returns
    -------
    np.ndarray
        Float64 vector of shape ``(10,)`` corresponding to Eq. (2) of the paper.
    """
    t = text or ""
    t_low = t.lower()
    comp_tok = max(0.0, float(completion_tokens))
    tot_tok = max(0.0, float(prompt_tokens)) + comp_tok
    budget_frac = tot_tok / max(1.0, float(budget_cap))

    is_stop = 1.0 if str(finish_reason).strip().lower() in STOP_REASONS else 0.0
    valid = 1.0 if bool(valid_answer) else 0.0

    think_close_count = t.count("</think>")
    think_closed = 1.0 if think_close_count > 0 else 0.0
    vis_len = len(t.split("</think>")[-1]) if think_close_count > 0 else len(t)

    n_boxed = float(t.count("\\boxed{"))
    n_hedge = float(sum(t_low.count(w) for w in hedge_words))
    hedge_rate = n_hedge / max(1.0, comp_tok / 100.0)
    n_lines = float(t.count("\n"))

    return np.array(
        [
            math.log1p(comp_tok),
            budget_frac,
            is_stop,
            valid,
            think_closed,
            math.log1p(max(0.0, float(vis_len))),
            min(5.0, n_boxed),
            math.log1p(max(0.0, n_hedge)),
            hedge_rate,
            math.log1p(max(0.0, n_lines)),
        ],
        dtype=np.float64,
    )
