#!/usr/bin/env bash
set -euo pipefail

echo "========== [1/5] Running Sanity Checks =========="
python tests/test_rewards.py
python tests/test_sanity.py

echo "========== [2/5] Evaluating Base Model =========="
python src/evaluate.py --run_name base

echo "========== [3/5] Running Multi-Seed Experiments (Seeds: 42, 43, 44) =========="
for S in 42 43 44; do
    echo "---------- Seed ${S}: DPO ----------"
    python src/train_dpo.py --seed "${S}"
    python src/evaluate.py --run_name "dpo_seed${S}" --adapter_path "outputs/dpo_seed${S}"

    echo "---------- Seed ${S}: PPO ----------"
    python src/train_ppo.py --seed "${S}"
    python src/evaluate.py --run_name "ppo_seed${S}" --adapter_path "outputs/ppo_seed${S}"

    echo "---------- Seed ${S}: GRPO-Std (G=8) ----------"
    python src/train_grpo.py --seed "${S}" --group_size 8 --generation_batch_size 8 --use_ext false
    python src/evaluate.py --run_name "grpo_std_g8_seed${S}" --adapter_path "outputs/grpo_std_g8_seed${S}"

    echo "---------- Seed ${S}: GRPO-Ext (G=4) ----------"
    python src/train_grpo.py --seed "${S}" --group_size 4 --use_ext true
    python src/evaluate.py --run_name "grpo_ext_g4_seed${S}" --adapter_path "outputs/grpo_ext_g4_seed${S}"
done

echo "========== [4/5] Running Ablation: GRPO-Ext (G=8, Seed 42) =========="
python src/train_grpo.py --seed 42 --group_size 8 --use_ext true --generation_batch_size 8
python src/evaluate.py --run_name "grpo_ext_g8_seed42" --adapter_path "outputs/grpo_ext_g8_seed42"

echo "========== [5/5] Generating IEEE Figures and LaTeX Table =========="
python src/plot_results.py

echo "========== [ALL DONE] Full experiments finished! =========="