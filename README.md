# RH-VoC: Receding-Horizon Value of Computation

Official reference implementation for **"Receding-Horizon Value of Computation: Uncertainty-Aware Adaptive Decision Fusion and Conflict-Triggered Arbitration for Mathematical Reasoning"**.

![RH-VoC Architecture](assets/rhvoc_architecture.png)

## Overview

**RH-VoC** is a three-stage black-box adaptive decision-fusion framework built around frozen pretrained LLMs and pluggable Process Reward Models (PRMs):

1. **Stage I — Structured Compact Solver & Black-Box Feature Extraction (`rhvoc/features.py`, `rhvoc/prompts.py`)**:
   Executes a compact four-step structured policy ($\pi_1$, `C1`) under the physical generation cap $B$ and extracts a 10-dimensional black-box behavioral state vector $\phi(s_1) \in \mathbb{R}^{10}$ from plain output text and token counts—with no access to logits, token log-probabilities, hidden states, or fine-tuning.
2. **Stage II — Disjoint-Split Bootstrap Ensemble Gating & Remaining-Budget Guard (`rhvoc/controller.py`)**:
   Fits offline-calibrated 50-member bootstrap $L_2$-regularized Logistic Regression ($C = 0.2$) and Ridge ($\alpha = 10.0$) ensembles on disjoint calibration rollouts ($N_{\text{train}} = 600$, zero exact or normalized question overlap with all evaluation sets). Escalation is authorized only when the VoC-inspired escalation score $\mathrm{VoC}(s_1) = \hat{p}_{\text{err}}(s_1) - \lambda \hat{C}_2(s_1)/10^3 - \beta \hat{\sigma}_{\text{err}}(s_1) \ge \tau$ **and** the remaining-budget guard $B_{\text{rem}} = B - T_1 \ge P_2 + C_{\min}$ ($C_{\min} = 128$) hold simultaneously.
3. **Stage III — Heterogeneous Escalation, Mathematical-Equivalence Consensus Short-Circuit & Conflict-Triggered Arbitration (`rhvoc/arbitration.py`, `rhvoc/equivalence.py`, `rhvoc/prm_scorers.py`)**:
   Escalated queries invoke an unconstrained solver ($\pi_2$) capped strictly at $B_{\text{rem}}$. Mathematically equivalent answers ($a_1 = a_2$, e.g., `\frac{1}{2}` and `0.5`) short-circuit at zero verifier cost, reserving single-pass step-level PRM scoring (or a verifier-free 2-vs-1 consensus fallback) strictly for valid conflicts ($a_1 \neq a_2$). Missing PRM step scores or token counts raise an explicit `ValueError` rather than silently falling back.

## Key Empirical Results

Summary on `DeepSeek-R1-Distill-Qwen-7B` across 2,819 official tasks (`MATH-500`, `GSM8K`, and 100% zero-shot `SVAMP`) under the combined generator and PRM token count ($\mathrm{SysTok} = \mathrm{GenTok} + \mathrm{PRMTok}$). Uncapped $N \in \{4, 8\}$ parallel curves (`SC(8)`, `BoN-PRM-8`, `WBoN-PRM-8`) apply a per-sample `2,400`-token limit without a global `5,120` cap, whereas `BoN-PRM-Cap5120-8` and all RH-VoC rows strictly enforce $\mathrm{GenTok}(x) \le 5{,}120$:

| Method | MATH-500 (%) | GSM8K (%) | SVAMP 0-Shot (%) | Macro Acc (%) | GenTok | PRMTok | SysTok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Direct` (greedy) | 83.20 | 87.57 | 89.30 | 86.69 | 857.3 | 0.0 | 857.3 |
| `C1` (Stage-I only) | 88.00 | 89.01 | 93.20 | 90.07 | 927.6 | 0.0 | 927.6 |
| `DEER` | 79.80 | 87.34 | 89.10 | 85.41 | 1,284.8 | 0.0 | 1,284.8 |
| `BoN-PRM-2` | 76.20 | 90.60 | 92.40 | 86.40 | 1,451.6 | 1,339.8 | 2,791.5 |
| `SC(8)` (uncapped) | 83.80 | 91.13 | 92.30 | 89.08 | 5,852.3 | 0.0 | 5,852.3 |
| `BoN-PRM-8` (uncapped) | 80.20 | **94.62** | **94.90** | 89.91 | 5,852.3 | 5,411.2 | 11,263.5 |
| `WBoN-PRM-8` (uncapped) | 84.80 | 94.54 | 94.80 | 91.38 | 5,852.3 | 5,411.2 | 11,263.5 |
| `BoN-PRM-Cap5120-8` | 76.60 | 94.54 | **94.90** | 88.68 | 3,729.1 | 3,329.9 | 7,059.0 |
| `RH-VoC-2v1 (Max-Acc)` (0-PRM) | 88.60 | 90.60 | 92.90 | 90.70 | 1,412.5 | 0.0 | 1,412.5 |
| **`RH-VoC-PRM (Balanced)`** | 88.20 | 89.92 | 94.10 | 90.74 | 1,088.3 | 33.6 | 1,122.0 |
| **`RH-VoC-PRM (High-Rec)`** | 88.80 | 91.89 | 94.20 | 91.63 | 1,249.2 | 67.1 | 1,316.2 |
| **`RH-VoC-PRM (Max-Acc)`** | **89.00** | 92.65 | 94.30 | **91.98** | 1,368.6 | 88.8 | 1,457.4 |

Relative to `WBoN-PRM-8` (91.38% at 11,264 tokens), `RH-VoC-PRM (Max-Acc)` attains comparable macro accuracy (91.98% vs. 91.38%, dataset-stratified paired bootstrap 95% CI `[-0.44, +1.67]` pp; pooled McNemar `-9`, `p = 0.507`; `+4.20` pp on `MATH-500`, `p = 3.09e-3`) while using 87.1% fewer total tokens and 98.4% fewer PRM tokens. Cross-backbone zero-shot transfer (`Gemma-3-4B-IT` on `MATH-500` & double-OOD `SVAMP`), unseen competition OOD (`OlympiadBench-Math-300`), and cross-architecture verifier evaluation (`RLHFlow/Llama3.1-8B-PRM-Deepseek-Data`, 10,900 scored traces across 4,619 model–task evaluations) are supported natively by the same frozen controller and verifier interfaces.

## Repository Structure

```text
.
├── rhvoc/
│   ├── prompts.py          # Stage-I structured C1 prompt, Stage-III Direct prompt, boxed parser
│   ├── equivalence.py      # Mathematical equivalence (LaTeX fractions/decimals + optional math_verify)
│   ├── features.py         # 10-D black-box behavioral feature extractor phi(s_1)
│   ├── controller.py       # 50-member bootstrap L2-LR + Ridge ensembles, OOF freezing, VoC gate
│   ├── arbitration.py      # Stage-III 4-branch fusion, strict PRM validation, 2-vs-1 fallback
│   ├── prm_scorers.py      # Step segmentation + Qwen2.5-Math-PRM-7B & Llama3.1-8B-PRM scorers
│   ├── leakage_audit.py    # Exact + normalized disjoint-split verification
│   └── stats.py            # Exact paired McNemar, Holm-Bonferroni FWER, paired bootstrap CI
├── scripts/
│   ├── run_quickstart_demo.py      # CPU-only end-to-end smoke demo (runs in ~2s, no GPU needed)
│   ├── reproduce_paper_tables.py   # Reproduces Tables 1, 2 (w/ bootstrap CIs), 4 & overlap audit
│   ├── export_public_eval_jsonl.py # Exports raw rollout logs into calibrate_and_evaluate JSONL format
│   ├── run_zero_leakage_audit.py   # CLI disjoint-split overlap auditor
│   ├── calibrate_and_evaluate.py   # Offline calibration, frozen evaluation, label-free transfer
│   ├── score_qwen_prm.py           # Batched bf16 single-pass scoring for Qwen2.5-Math-PRM-7B
│   └── score_llama_prm.py          # Batched bf16 causal scoring for Llama3.1-8B-PRM
├── artifacts/
│   ├── leakage_audit_primary.json       # Verified 0-overlap audit (600 train vs. 2,819 test)
│   ├── leakage_audit_olympiadbench.json # Verified 0-overlap audit (300 OlympiadBench vs. 3,419 known)
│   └── paper_results/                   # Sealed JSON reports reproducing Tables 1, 2, 4, and 5
├── tests/
│   └── test_rhvoc.py       # Unit tests for features, budget guard, math equivalence, strict PRM & stats
├── assets/
│   └── rhvoc_architecture.png
├── requirements.txt
└── LICENSE
```

## Installation

Core CPU dependencies (calibration, gating, arbitration, split auditing, statistical testing):

```bash
pip install -r requirements.txt
```

For GPU inference and PRM step scoring (`Qwen2.5-Math-PRM-7B`, `RLHFlow/Llama3.1-8B-PRM-Deepseek-Data`), additionally install `torch`, `transformers`, and `vllm` matching your CUDA environment. For symbolic LaTeX grading on `MATH-500`/`OlympiadBench`, optionally install `math-verify`.

## Quickstart & Table Verification (CPU, ~2 Seconds)

Run the self-contained smoke demo, unit test suite, and paper-table verification script without downloading model weights:

```bash
python scripts/run_quickstart_demo.py
python scripts/reproduce_paper_tables.py
python -m unittest discover -s tests -v
```

> **Data Availability & Per-Item Rollouts (Elsevier Option C):** All four benchmarks and all four model checkpoints are publicly available open-source resources (Section 1 below). This repository directly archives the frozen controller (`artifacts/paper_results/CONTROLLER_FROZEN.json`), zero-leakage overlap audits (`artifacts/leakage_audit_*.json`), live H100 latency per-item records (`artifacts/paper_results/live_latency_200.jsonl`), Dynasor per-item scored records (`artifacts/paper_results/dynasor_scored.jsonl`), and sealed stage-level JSON reports reproducing Tables 1, 2, 4, and 5 via `python scripts/reproduce_paper_tables.py`. Full multi-sample per-item raw chain-of-thought generation and step-level PRM trajectory archives (e.g., `data/calibration_600.jsonl`, `data/test_2819.jsonl`) are not hosted directly on GitHub due to large storage size and because they can be regenerated from the public benchmarks and checkpoints using the released scripts (`calibrate_and_evaluate.py`, `score_*_prm.py`, `export_public_eval_jsonl.py`). Archived per-item trajectories are available from the corresponding author (`llb3457322448@gmail.com`) upon reasonable request.

## Reproducing the Full Pipeline

### 1. Public Models & Benchmarks
All checkpoints and benchmarks are publicly available open-source resources:
- **Generators**: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, `google/gemma-3-4b-it`
- **Process Reward Models**: `Qwen/Qwen2.5-Math-PRM-7B`, `RLHFlow/Llama3.1-8B-PRM-Deepseek-Data`
- **Benchmarks**: `MATH-500` (`HuggingFaceH4/MATH-500`), `GSM8K` (`openai/gsm8k`), `SVAMP` (`ChilleD/SVAMP`), `OlympiadBench` (`Hothan/OlympiadBench`, `OE_TO_maths_en_COMP`)

### 2. Zero-Leakage SHA-256 Audit

```bash
python scripts/run_zero_leakage_audit.py \
  --calibration-jsonl data/calibration_600.jsonl \
  --test-jsonl data/math500_test.jsonl data/gsm8k_test.jsonl data/svamp_test.jsonl \
  --output-json outputs/leakage_audit.json
```

### 3. Single-Pass PRM Scoring (Only on Conflicting Candidate Pairs)

```bash
# Primary verifier: Qwen2.5-Math-PRM-7B
python scripts/score_qwen_prm.py \
  --model-name-or-path Qwen/Qwen2.5-Math-PRM-7B \
  --input-jsonl data/conflict_candidates.jsonl \
  --output-jsonl outputs/qwen_prm_scores.jsonl

# Cross-architecture verifier: RLHFlow/Llama3.1-8B-PRM-Deepseek-Data
python scripts/score_llama_prm.py \
  --model-name-or-path RLHFlow/Llama3.1-8B-PRM-Deepseek-Data \
  --input-jsonl data/conflict_candidates.jsonl \
  --output-jsonl outputs/llama_prm_scores.jsonl
```

### 4. Offline Calibration & Out-of-Sample Evaluation

```bash
# In-family frozen OOF quantiles (Balanced / High-Rec / Max-Acc, seed=20261202)
python scripts/calibrate_and_evaluate.py \
  --calibration-jsonl data/calibration_600.jsonl \
  --test-jsonl data/test_2819.jsonl \
  --budget 5120 --cost-weight 0.04 --risk-weight 0.25 --seed 20261202 \
  --save-controller outputs/rhvoc_controller_seed20261202.pkl \
  --output-json outputs/eval_report.json

# Label-free cross-backbone / OOD transfer (e.g., Top-50% target escalation rate)
python scripts/calibrate_and_evaluate.py \
  --calibration-jsonl data/calibration_600.jsonl \
  --test-jsonl data/gemma_svamp_1000.jsonl \
  --target-escalation-rate 0.50 \
  --output-json outputs/gemma_svamp_zeroshot_report.json
```

## Citation

If you find RH-VoC useful in your research, please cite:

```bibtex
@article{lu2026rhvoc,
  title={Receding-Horizon Value of Computation: Uncertainty-Aware Adaptive Decision Fusion and Conflict-Triggered Arbitration for Mathematical Reasoning},
  author={Lu, Libo},
  journal={Manuscript under review},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
