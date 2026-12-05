"""Exact and whitespace/case-normalized SHA-256 zero-leakage verification."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class LeakageAuditResult:
    """Summary of exact and normalized SHA-256 overlap verification."""

    calibration_count: int
    evaluation_count: int
    exact_overlap_count: int
    normalized_overlap_count: int
    leakage_free_verified: bool
    overlapping_indices: List[int]


def sha256_text(text: str) -> str:
    """Return the UTF-8 SHA-256 hex digest of ``text``."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def normalize_question(text: str) -> str:
    """Collapse whitespace and lowercase a question string for near-duplicate auditing."""
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def verify_zero_leakage(
    calibration_questions: Iterable[str],
    evaluation_questions: Iterable[str],
) -> LeakageAuditResult:
    """Audit exact and normalized SHA-256 disjointness between calibration and evaluation sets."""
    cal_list = list(calibration_questions)
    eval_list = list(evaluation_questions)

    eval_exact = {sha256_text(q) for q in eval_list}
    eval_norm = {sha256_text(normalize_question(q)) for q in eval_list}

    exact_hits = 0
    norm_hits = 0
    overlap_indices: List[int] = []

    for idx, q in enumerate(cal_list):
        eh = sha256_text(q)
        nh = sha256_text(normalize_question(q))
        is_exact = eh in eval_exact
        is_norm = nh in eval_norm
        if is_exact:
            exact_hits += 1
        if is_norm:
            norm_hits += 1
        if is_exact or is_norm:
            overlap_indices.append(idx)

    return LeakageAuditResult(
        calibration_count=len(cal_list),
        evaluation_count=len(eval_list),
        exact_overlap_count=exact_hits,
        normalized_overlap_count=norm_hits,
        leakage_free_verified=(exact_hits == 0 and norm_hits == 0),
        overlapping_indices=overlap_indices,
    )
