# IOTA5201 Final Project
This repository (mirrored on GitHub as
[RL-Learning](https://github.com/Boluo-guojiang/RL-Learning)) contains the
v1 experimental pipeline for an IOTA5201 final project: reproducing and
comparing three alignment paradigms — offline **DPO**, online **PPO**, and
**GRPO** (DeepSeekMath-style group-relative policy optimization) — on a
small language model (Qwen2.5-0.5B-Instruct) for the GSM8K math-reasoning
benchmark, together with a reward extension (**GRPO-Ext**) that adds
rule-based format and length shaping terms.

> **Upgraded version:** the maintained codebase with all bug fixes, extended
> evaluation metrics, and pinned dependencies lives at
> **[Boluo-guojiang/rl-v2](https://github.com/Boluo-guojiang/rl-v2)**.
> Results reported in the paper are based on this v1 pipeline.

## Design Philosophy

The project follows a **reproduce–extend** template:

1. **Reproduce** GRPO on a frozen instruction-tuned Qwen2.5-0.5B-Instruct
   backbone with LoRA adapters, using only rule-based, verifiable rewards —
   no learned reward model — under a single-GPU (Tesla T4) budget.
2. **Extend** the reward with two lightweight rule-based shaping terms:
   a binary format-compliance reward and a token-length penalty
   (**GRPO-Ext**), and ablate the group sampling size (G=4 vs. G=8).
3. **Compare** the paradigms in a controlled, unified setting: identical
   backbone, identical prompts (system message requiring
   `<reasoning>...</reasoning>` and `<answer>...</answer>` tags), identical
   data split (first 300 GSM8K training prompts / 200 held-out test
   problems), greedy-decoding evaluation, and multiple random seeds.

The guiding question is the **accuracy–format–length trilemma** in
small-model alignment: a frozen 0.5B base model is accurate but
format-blind and verbose; offline DPO buys format compliance at the cost of
reasoning collapse; GRPO-Std keeps accuracy but learns no format; and only
the shaped reward (GRPO-Ext) reaches the usable region of high accuracy,
high format compliance, and controlled length.

## Repository Structure

| Path | Description |
|---|---|
| `configs/base_config.yaml` | Shared config: model, GSM8K data split, LoRA, training, evaluation |
| `configs/dpo.yaml` | DPO: β=0.1, rollout-based rejected sampling |
| `configs/ppo.yaml` | PPO: clip ε, KL coefficient, rollout temperature |
| `configs/grpo.yaml` | GRPO: group size, β, reward weights, length penalty |
| `src/data_utils.py` | GSM8K loading, chat prompt, answer extraction / parsing |
| `src/rewards.py` | Accuracy / format / length rewards; GRPO reward assembly; PPO scoring |
| `src/train_dpo.py` | DPO training: base-model rollouts → wrong answers as rejected, gold as chosen |
| `src/train_ppo.py` | PPO training loop (actor LoRA + critic value head) |
| `src/train_grpo.py` | GRPO training via TRL `GRPOTrainer` (Std / Ext reward variants) |
| `src/evaluate.py` | Greedy-decoding evaluation: Pass@1, format rate, truncation rate, token length |
| `src/exp_utils.py` | YAML config merge, experiment-directory setup |
| `src/plot_results.py` | IEEE-style figures (accuracy/format, efficiency trade-off) and LaTeX tables |
| `script/run_full_experiments.sh` | Full pipeline: sanity checks → base eval → multi-seed training+evaluation → plots |
| `script/run_local.sh` | Local CPU smoke test (small samples, full pipeline) |
| `tests/` | Unit tests for reward edge cases and training sanity checks |
| `notebook-iota5201.ipynb` | Kaggle notebook snapshot of the full pipeline |
| `IOTA5201_final_report.tex` | IEEE double-column final report (figures required beside the file) |

## Reproduction

### 1. Environment

```bash
pip install -r requirements.txt
```

Python ≥ 3.10 with PyTorch, Transformers ≥ 4.45, TRL ≥ 0.12, PEFT, Datasets,
and Accelerate. The GSM8K dataset and the Qwen2.5-0.5B-Instruct checkpoint
are downloaded automatically from Hugging Face on first run.

### 2. Local smoke test (CPU, small samples)

```bash
bash script/run_local.sh
```

Runs the sanity checks, evaluates the base model on 2 samples, then trains
and evaluates DPO, PPO, and GRPO-Ext end to end (debug mode).

### 3. Full experiments (GPU recommended)

```bash
bash script/run_full_experiments.sh
```

- Sanity checks and base-model evaluation (200 test problems)
- Seeds 42/43/44 × {DPO, PPO, GRPO-Std (G=4), GRPO-Ext (G=4)}, each
  followed by evaluation
- Ablation: GRPO-Ext (G=8, seed 42)
- Figures (`results/figures/`) and LaTeX tables; per-run metrics are written
  to `results/metrics/*.json`, and the merged configuration of every run is
  saved as `outputs/<run>/resolved_config.yaml`.

### 4. Compile the report

```bash
pdflatex IOTA5201_final_report.tex
```

The two figures referenced by the report (`fig1_accuracy_format.pdf`,
`fig2_efficiency_tradeoff.pdf`) must be placed next to the `.tex` file.

## AI Usage Statement

The reproduction algorithms, the reward-function design, and the testing and
evaluation methodology were designed by the author. AI tools assisted with
code review, data processing,typesetting and translating.
All AI-generated content has been manually reviewed and verified.

## Upgraded Version

A thoroughly revised version of this pipeline — optimized PPO (active clipping,
KL gradient), corrected answer matching, extended evaluation metrics
(sampled pass@k / majority vote, per-token KL, format-conditioned accuracy,
degeneration diagnostics), training-curve logging, pinned dependencies, and
a full test suite — is available at:

**[https://github.com/Boluo-guojiang/rl-v2](https://github.com/Boluo-guojiang/rl-v2)**

Due to time and computation force limits, results of rl-v2 haven't been analyzed in the written report.

By Dec 5th 2026, rl-v2 has been proved to be valid, and runnable in kaggle platform.

*If you have any question, feel free to contact via : yyou034@connect.hkust-gz.edu.cn*