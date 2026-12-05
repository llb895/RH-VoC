"""Prompt templates and deterministic answer extraction utilities for RH-VoC."""

from __future__ import annotations

import re

STAGE1_STRUCTURED_PROMPT_TEMPLATE = (
    "Use these steps when helpful: "
    "(1) Identify the relevant quantities and what the question asks for; "
    "(2) Translate the problem into equations or arithmetic relationships; "
    "(3) Compute intermediate values carefully; "
    "(4) Combine the values and report one explicit final answer in \\boxed{{...}}.\n\n"
    "Problem:\n{question}"
)


def build_stage1_prompt(question: str) -> str:
    """Wrap a mathematical problem with the Stage-I four-step structured scaffold (policy pi_1 / C1)."""
    return STAGE1_STRUCTURED_PROMPT_TEMPLATE.format(question=question.strip())


def build_stage3_direct_prompt(question: str) -> str:
    """Construct the Stage-III unconstrained direct solver prompt (policy pi_2 / Direct)."""
    return (
        "Solve the following problem carefully and put your final answer within \\boxed{...}.\n\n"
        f"Problem:\n{question.strip()}"
    )


def extract_boxed_answer(text: str) -> str:
    """Extract the content of the last balanced ``\\boxed{...}`` expression."""
    if not text:
        return ""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def extract_gsm8k_gold(answer_text: str) -> str:
    """Parse the canonical ``#### <number>`` gold answer format used in GSM8K."""
    match = re.search(r"####\s*([^\n]+)", answer_text or "")
    if not match:
        return ""
    return match.group(1).strip().replace(",", "")
