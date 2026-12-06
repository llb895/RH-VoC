"""RH-VoC: Receding-Horizon Value of Computation for Mathematical Reasoning."""

from .arbitration import (
    ArbitrationResult,
    Stage3Outcome,
    aggregate_step_rewards,
    arbitrate_stage3,
    evaluate_2v1_fallback,
)
from .controller import RHVoCConfig, RHVoCController, Stage1State
from .equivalence import answers_equivalent, normalize_math_string
from .features import FEATURE_NAMES, HEDGE_WORDS, extract_stage1_features
from .leakage_audit import LeakageAuditResult, normalize_question, sha256_text, verify_zero_leakage
from .prompts import (
    STAGE1_STRUCTURED_PROMPT_TEMPLATE,
    build_stage1_prompt,
    build_stage3_direct_prompt,
    extract_boxed_answer,
)
from .stats import holm_bonferroni, mcnemar_exact, paired_bootstrap_ci

__all__ = [
    "ArbitrationResult",
    "FEATURE_NAMES",
    "HEDGE_WORDS",
    "LeakageAuditResult",
    "RHVoCConfig",
    "RHVoCController",
    "STAGE1_STRUCTURED_PROMPT_TEMPLATE",
    "Stage1State",
    "Stage3Outcome",
    "aggregate_step_rewards",
    "answers_equivalent",
    "arbitrate_stage3",
    "build_stage1_prompt",
    "build_stage3_direct_prompt",
    "evaluate_2v1_fallback",
    "extract_boxed_answer",
    "extract_stage1_features",
    "holm_bonferroni",
    "mcnemar_exact",
    "normalize_math_string",
    "normalize_question",
    "paired_bootstrap_ci",
    "sha256_text",
    "verify_zero_leakage",
]
