import datetime
import json
import os
import random

import torch
import yaml
from transformers import TrainerCallback


class JSONLLogger(TrainerCallback):
    """把 Trainer 的 on_log 指标逐行追加写入 JSONL 文件。
    report_to="none" 时训练曲线（loss/reward/KL 等）不再只存在于 stdout。"""

    def __init__(self, log_path: str):
        self.log_path = log_path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        record = {"step": state.global_step}
        for k, v in logs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            try:
                json.dumps(v)  # 只保留可 JSON 序列化的标量
                record[k] = v
            except (TypeError, ValueError):
                continue
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def set_seed(seed: int, use_cuda: bool) -> None:
    """固定 Python/Torch/cuDNN 随机源，保证同 seed 可复现。
    cudnn.deterministic 会禁用非确定性卷积/注意力算法（略有性能损失）。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并两个字典，override 中的值会覆盖 base"""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(algo_config_path: str, base_config_path: str = "configs/base_config.yaml", overrides: dict = None) -> dict:
    """加载并合并公共配置、算法专用配置以及命令行覆盖项"""
    with open(base_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    with open(algo_config_path, "r", encoding="utf-8") as f:
        algo_cfg = yaml.safe_load(f)

    cfg = deep_merge(cfg, algo_cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def setup_run_dir(exp_name: str, seed: int, config: dict, base_dir: str = "outputs") -> tuple[str, str]:
    """自动创建 {base_dir}/{exp_name}_seed{seed}/ 并保存合并后的 resolved_config.yaml"""
    run_name = f"{exp_name}_seed{seed}"
    output_dir = os.path.join(base_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)

    resolved = dict(config)
    resolved["meta"] = {
        "run_name": run_name,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    config_path = os.path.join(output_dir, "resolved_config.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)

    print(f"[Experiment] Output dir: {output_dir}")
    return output_dir, run_name