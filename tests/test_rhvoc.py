"""Unit tests verifying RH-VoC feature extraction, formal guarantees, PRM helpers, and statistics."""

from __future__ import annotations

import math
import unittest

import numpy as np

from rhvoc import (
    FEATURE_NAMES,
    RHVoCConfig,
    RHVoCController,
    Stage1State,
    aggregate_step_rewards,
    answers_equivalent,
    arbitrate_stage3,
    extract_boxed_answer,
    extract_stage1_features,
    holm_bonferroni,
    mcnemar_exact,
    verify_zero_leakage,
)
from rhvoc.prm_scorers import build_prm_steps, find_subsequence_end_positions


class TestRHVoC(unittest.TestCase):
    def test_boxed_answer_extraction_handles_nested_braces(self) -> None:
        text = r"First try \boxed{1}. Wait, corrected result is \boxed{\frac{4}{3}}."
        self.assertEqual(extract_boxed_answer(text), r"\frac{4}{3}")
        self.assertEqual(extract_boxed_answer("No boxed output here"), "")

    def test_blackbox_feature_vector_shape_and_values(self) -> None:
        text = "<think>Wait, let me recheck.\nStep 2.</think>\nAnswer: \\boxed{42}"
        phi = extract_stage1_features(
            text=text,
            prompt_tokens=100,
            completion_tokens=400,
            finish_reason="stop",
            valid_answer=True,
            budget_cap=5120,
        )
        self.assertEqual(phi.shape, (len(FEATURE_NAMES),))
        self.assertAlmostEqual(phi[0], math.log1p(400.0))
        self.assertAlmostEqual(phi[1], 500.0 / 5120.0)
        self.assertEqual(phi[2], 1.0)  # finish_stop
        self.assertEqual(phi[3], 1.0)  # valid_answer
        self.assertEqual(phi[4], 1.0)  # think_tag_closed
        self.assertEqual(phi[6], 1.0)  # boxed_count_capped5
        self.assertGreater(phi[7], 0.0)  # hedging detected

    def test_proposition1_hard_budget_feasibility_and_monotonicity(self) -> None:
        rng = np.random.default_rng(42)
        n = 120
        X = rng.normal(size=(n, 10))
        y_err = (X[:, 0] + rng.normal(scale=0.5, size=n) > 0.3).astype(np.int32)
        c2 = np.clip(600 + 250 * X[:, 1] + rng.normal(scale=80, size=n), 150, 3000)

        cfg = RHVoCConfig(budget_cap=5120, c_min=128, n_bags=10, seed=20261202)
        ctrl = RHVoCController(cfg).fit(X, y_err, c2)

        t1 = rng.integers(300, 5120, size=n)
        p2 = np.full(n, 90, dtype=np.int64)

        # Monotonicity in tau (Proposition 1(ii))
        esc_low, _, cap_low = ctrl.should_escalate_batch(X, t1, p2, threshold=ctrl.thresholds_["Max-Acc"])
        esc_mid, _, _ = ctrl.should_escalate_batch(X, t1, p2, threshold=ctrl.thresholds_["High-Rec"])
        esc_hi, _, _ = ctrl.should_escalate_batch(X, t1, p2, threshold=ctrl.thresholds_["Balanced"])
        self.assertTrue(np.all(esc_hi <= esc_mid))
        self.assertTrue(np.all(esc_mid <= esc_low))

        # Monotonicity in lambda and beta
        esc_lam0, _, _ = ctrl.should_escalate_batch(X, t1, p2, threshold=0.0, cost_weight_lambda=0.0)
        esc_lam1, _, _ = ctrl.should_escalate_batch(X, t1, p2, threshold=0.0, cost_weight_lambda=0.10)
        self.assertTrue(np.all(esc_lam1 <= esc_lam0))

        esc_b0, _, _ = ctrl.should_escalate_batch(X, t1, p2, threshold=0.0, risk_weight_beta=0.0)
        esc_b1, _, _ = ctrl.should_escalate_batch(X, t1, p2, threshold=0.0, risk_weight_beta=0.50)
        self.assertTrue(np.all(esc_b1 <= esc_b0))

        # Hard-budget feasibility (Proposition 1(i))
        for i in range(n):
            if esc_low[i]:
                self.assertGreaterEqual(cap_low[i], cfg.c_min)
                self.assertLessEqual(int(t1[i]) + int(p2[i]) + int(cap_low[i]), cfg.budget_cap)

        # Single-state gate check
        st = Stage1State(
            text="\\boxed{7}",
            answer="7",
            valid=True,
            prompt_tokens=100,
            completion_tokens=4950,
            finish_reason="stop",
            stage3_prompt_tokens=90,
        )
        decision = ctrl.gate_single(st, threshold=-1e9)
        self.assertFalse(decision["escalate"])
        self.assertFalse(decision["feasible"])

    def test_stage3_consensus_short_circuit_and_conflict_only_prm(self) -> None:
        # Consensus short-circuit: zero PRM tokens
        out_agree = arbitrate_stage3(
            answer_1="42",
            valid_1=True,
            tokens_1=600,
            escalate=True,
            answer_2="42",
            valid_2=True,
            tokens_2=700,
            prm_tokens_1=500,
            prm_tokens_2=600,
        )
        self.assertEqual(out_agree.branch, "consensus_short_circuit")
        self.assertFalse(out_agree.prm_invoked)
        self.assertEqual(out_agree.prm_tokens, 0)

        # Valid conflict triggers PRM
        out_conflict = arbitrate_stage3(
            answer_1="1610",
            valid_1=True,
            tokens_1=600,
            escalate=True,
            answer_2="826",
            valid_2=True,
            tokens_2=700,
            prm_steps_1=[0.99, 0.98, 0.009, 0.99],
            prm_steps_2=[0.99, 0.99, 0.98, 0.99],
            prm_tokens_1=500,
            prm_tokens_2=600,
            fusion_rule="log_prod",
        )
        self.assertEqual(out_conflict.branch, "prm_arbitration")
        self.assertTrue(out_conflict.prm_invoked)
        self.assertEqual(out_conflict.final_answer, "826")
        self.assertEqual(out_conflict.prm_tokens, 1100)

        # Verifier-free 2-vs-1 fallback
        out_2v1 = arbitrate_stage3(
            answer_1="1610",
            valid_1=True,
            tokens_1=600,
            escalate=True,
            answer_2="826",
            valid_2=True,
            tokens_2=700,
            use_prm=False,
            tiebreak_answer="826",
            tiebreak_valid=True,
            tiebreak_tokens=500,
        )
        self.assertEqual(out_2v1.branch, "fallback_2v1")
        self.assertEqual(out_2v1.final_answer, "826")
        self.assertEqual(out_2v1.prm_tokens, 0)

    def test_mathematical_equivalence_consensus_and_missing_prm_validation(self) -> None:
        # Equivalent forms such as \frac{1}{2} and 0.5 must short-circuit at zero PRM cost
        self.assertTrue(answers_equivalent(r"\frac{1}{2}", "0.5"))
        self.assertTrue(answers_equivalent(r"\dfrac{3}{4}", "0.75"))
        self.assertTrue(answers_equivalent(r"-\frac{2}{4}", "-0.50"))
        self.assertTrue(answers_equivalent("1,000", "1000"))
        self.assertFalse(answers_equivalent(r"\frac{1}{2}", r"\frac{1}{3}"))

        out_equiv = arbitrate_stage3(
            answer_1=r"\frac{1}{2}",
            valid_1=True,
            tokens_1=600,
            escalate=True,
            answer_2="0.5",
            valid_2=True,
            tokens_2=700,
            use_prm=True,
        )
        self.assertEqual(out_equiv.branch, "consensus_short_circuit")
        self.assertFalse(out_equiv.prm_invoked)
        self.assertEqual(out_equiv.prm_tokens, 0)

        # Verifier-free 2-vs-1 also respects mathematical equivalence
        out_2v1_eq = arbitrate_stage3(
            answer_1="1",
            valid_1=True,
            tokens_1=600,
            escalate=True,
            answer_2=r"\frac{1}{2}",
            valid_2=True,
            tokens_2=700,
            use_prm=False,
            tiebreak_answer="0.5",
            tiebreak_valid=True,
            tiebreak_tokens=400,
        )
        self.assertEqual(out_2v1_eq.branch, "fallback_2v1")
        self.assertEqual(out_2v1_eq.chosen_stage, 2)

        # Missing PRM step scores must raise ValueError instead of silently logging prm_invoked=True, prm_tokens=0
        with self.assertRaises(ValueError):
            arbitrate_stage3(
                answer_1="1610",
                valid_1=True,
                tokens_1=600,
                escalate=True,
                answer_2="826",
                valid_2=True,
                tokens_2=700,
                use_prm=True,
            )

        # Missing/zero PRM token counts with PRM steps must also raise ValueError
        with self.assertRaises(ValueError):
            arbitrate_stage3(
                answer_1="1610",
                valid_1=True,
                tokens_1=600,
                escalate=True,
                answer_2="826",
                valid_2=True,
                tokens_2=700,
                prm_steps_1=[0.9, 0.2],
                prm_steps_2=[0.95, 0.96],
                prm_tokens_1=0,
                prm_tokens_2=0,
                use_prm=True,
            )

    def test_step_fusion_rules_and_llama_header_matching(self) -> None:
        probs = [0.9, 0.5, 0.8]
        self.assertAlmostEqual(aggregate_step_rewards(probs, "min"), 0.5)
        self.assertAlmostEqual(aggregate_step_rewards(probs, "mean"), (0.9 + 0.5 + 0.8) / 3.0)
        self.assertAlmostEqual(aggregate_step_rewards(probs, "last"), 0.8)
        self.assertAlmostEqual(aggregate_step_rewards(probs, "log_prod"), sum(math.log(p) for p in probs))

        steps = build_prm_steps("<think>Step 1: 2 + 2 = 4.\n\nStep 2: 4 + 3 = 7.</think>\n\n\\boxed{7}")
        self.assertEqual(len(steps), 3)

        # Ensure arithmetic '+' token (10) inside user content is NOT falsely matched
        hdr = [128006, 78191, 128007, 271, 10]
        seq = [1, 2, 10, 3, 4] + hdr + [128009, 5, 10, 6] + hdr + [128009]
        positions = find_subsequence_end_positions(seq, hdr)
        self.assertEqual(positions, [9, 18])

    def test_zero_leakage_and_statistics(self) -> None:
        clean = verify_zero_leakage(["What is 2+2?"], ["What is 3+3?"])
        self.assertTrue(clean.leakage_free_verified)

        leaked = verify_zero_leakage(["What is   2+2?"], ["what is 2+2?"])
        self.assertFalse(leaked.leakage_free_verified)
        self.assertEqual(leaked.exact_overlap_count, 0)
        self.assertEqual(leaked.normalized_overlap_count, 1)

        mc = mcnemar_exact([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
        self.assertEqual(mc["wins"], 8)
        self.assertEqual(mc["losses"], 0)
        self.assertLess(mc["p_value"], 0.01)

        adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)


if __name__ == "__main__":
    unittest.main()
