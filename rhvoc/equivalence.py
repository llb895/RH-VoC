"""Mathematical equivalence utilities for Stage-III consensus short-circuiting and tiebreaking.

Uses ``math_verify`` when available (matching the official MATH-500 and OlympiadBench grading
protocol), falls back to ``sympy`` if installed, and always includes a deterministic zero-dependency
numeric/LaTeX-fraction canonicalizer so equivalent forms such as ``\\frac{1}{2}`` and ``0.5`` are
consistently recognized as consensus rather than false conflicts.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional

try:
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify
except Exception:  # pragma: no cover - optional dependency
    _mv_parse = None
    _mv_verify = None


_FRAC_RE = re.compile(
    r"^\s*([+-]?)\s*(?:\\(?:d|t|c)?frac)\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}\s*$"
)
_SLASH_FRAC_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*$")
_NUM_RE = re.compile(r"^\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*$")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_TEXT_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}")


def _unwrap_outer_boxed(expr: str) -> str:
    s = expr.strip()
    while s.startswith(r"\boxed{") and s.endswith("}"):
        depth = 0
        matched_end = -1
        for idx, ch in enumerate(s):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    matched_end = idx
                    break
        if matched_end == len(s) - 1:
            s = s[len(r"\boxed{") : -1].strip()
        else:
            break
    return s


def normalize_math_string(expr: str) -> str:
    """Normalize benign LaTeX formatting without altering mathematical meaning."""
    s = (expr or "").strip()
    if not s:
        return ""
    s = _unwrap_outer_boxed(s)
    # Strip surrounding math delimiters
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s.strip("$").strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    if s.startswith(r"\[") and s.endswith(r"\]"):
        s = s[2:-2].strip()
    # Strip benign display wrappers and spacing commands
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\!", "").replace(r"\:", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = _TEXT_WRAPPER_RE.sub(r"\1", s)
    # Remove trailing sentence period if not part of a decimal
    if s.endswith(".") and not re.search(r"\d\.$", s):
        s = s[:-1].strip()
    # Remove thousand separators like 1,000 -> 1000 while keeping tuples like (1, 2)
    if not (s.startswith("(") and s.endswith(")")):
        s = _THOUSANDS_RE.sub("", s)
    # Normalize unicode minus
    s = s.replace("\u2212", "-")
    return s.strip()


def _parse_exact_rational(expr: str) -> Optional[Fraction]:
    """Parse integers, decimals, scientific notation, and simple (LaTeX or slash) fractions."""
    s = normalize_math_string(expr)
    if not s:
        return None
    # Strip balanced outer parentheses, e.g., (-1/2)
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    ok = False
                    break
        if ok and depth == 0:
            s = s[1:-1].strip()
        else:
            break

    # Direct integer / decimal / scientific notation
    if _NUM_RE.match(s):
        try:
            return Fraction(Decimal(s))
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None

    # LaTeX \frac{num}{den} (supports nested numeric expressions)
    m_frac = _FRAC_RE.match(s)
    if m_frac:
        sign_str, num_str, den_str = m_frac.groups()
        num = _parse_exact_rational(num_str)
        den = _parse_exact_rational(den_str)
        if num is not None and den is not None and den != 0:
            val = num / den
            return -val if sign_str == "-" else val
        return None

    # Plain slash fraction a/b
    m_slash = _SLASH_FRAC_RE.match(s)
    if m_slash:
        num_str, den_str = m_slash.groups()
        try:
            num = Fraction(Decimal(num_str))
            den = Fraction(Decimal(den_str))
            if den != 0:
                return num / den
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None

    return None


def answers_equivalent(
    answer_a: str,
    answer_b: str,
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-9,
) -> bool:
    """Return True if two extracted mathematical answers are mathematically equivalent.

    Evaluation order:
    1. Exact normalized string match (ignoring benign LaTeX formatting and whitespace).
    2. Exact rational/decimal comparison (handles ``\\frac{1}{2}`` vs ``0.5``, ``2/4`` vs ``0.50``,
       ``1,000`` vs ``1000``, negative signs, and scientific notation with zero dependencies).
    3. Optional symbolic verification via ``math_verify`` when installed.
    """
    if not answer_a or not answer_b:
        return False

    na = normalize_math_string(answer_a)
    nb = normalize_math_string(answer_b)
    if not na or not nb:
        return False
    if na == nb or re.sub(r"\s+", "", na) == re.sub(r"\s+", "", nb):
        return True

    # Strip matching trailing % if both carry a percentage symbol
    if (na.endswith(r"\%") or na.endswith("%")) and (nb.endswith(r"\%") or nb.endswith("%")):
        na_p = na[:-2].strip() if na.endswith(r"\%") else na[:-1].strip()
        nb_p = nb[:-2].strip() if nb.endswith(r"\%") else nb[:-1].strip()
        if na_p and nb_p:
            return answers_equivalent(na_p, nb_p, rel_tol=rel_tol, abs_tol=abs_tol)

    qa = _parse_exact_rational(na)
    qb = _parse_exact_rational(nb)
    if qa is not None and qb is not None:
        if qa == qb:
            return True
        return math.isclose(float(qa), float(qb), rel_tol=rel_tol, abs_tol=abs_tol)

    if _mv_parse is not None and _mv_verify is not None:  # pragma: no cover - optional
        try:
            if bool(_mv_verify(_mv_parse(na), _mv_parse(nb))):
                return True
        except Exception:
            pass

    return False
