import datetime
import os
import yaml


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