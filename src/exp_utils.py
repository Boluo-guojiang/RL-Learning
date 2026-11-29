import datetime
import os
import yaml


def setup_run_dir(exp_name: str, seed: int, config: dict, base_dir: str = "outputs") -> tuple[str, str]:
    """
    自动创建 {base_dir}/{exp_name}_seed{seed}/ 目录，
    并将合并后的最终配置写入 resolved_config.yaml。
    """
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