#!/usr/bin/env bash
set -e  # 只要任何一步报错，立刻终止脚本，方便排查

echo "========== [1/6] Running Sanity Checks =========="
python tests/test_rewards.py
python tests/test_sanity.py

echo "========== [2/6] Evaluating Base Model (2 samples) =========="
python src/evaluate.py --run_name base --num_samples 2

echo "========== [3/6] Testing DPO Pipeline =========="
python src/train_dpo.py --seed 42
python src/evaluate.py --run_name dpo_seed42 --adapter_path outputs/dpo_seed42 --num_samples 2

echo "========== [4/6] Testing PPO Pipeline =========="
python src/train_ppo.py --seed 42
python src/evaluate.py --run_name ppo_seed42 --adapter_path outputs/ppo_seed42 --num_samples 2

echo "========== [5/6] Testing GRPO Pipeline (G=4, Ext) =========="
python src/train_grpo.py --seed 42 --group_size 4 --use_ext true
python src/evaluate.py --run_name grpo_ext_g4_seed42 --adapter_path outputs/grpo_ext_g4_seed42 --num_samples 2

echo "========== [6/6] Testing Plotting & LaTeX Table =========="
python src/plot_results.py

echo "========== [ALL PASSED] Local smoke test finished! =========="