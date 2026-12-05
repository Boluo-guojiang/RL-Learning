import argparse
import os

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from data_utils import load_gsm8k_dataset
from exp_utils import JSONLLogger, load_config, setup_run_dir, set_seed
from rewards import build_grpo_reward_funcs


def resolve_generation_batch_size(cfg: dict, group_size: int) -> int:
    """按优先级解析 generation_batch_size：显式配置 > max(8, group_size)。"""
    g_cfg = cfg.get("grpo", {})
    t_cfg = cfg.get("training", {})

    custom_gen_bs = g_cfg.get("generation_batch_size")
    if custom_gen_bs is None:
        custom_gen_bs = t_cfg.get("generation_batch_size")

    if custom_gen_bs is not None:
        gen_bs = int(custom_gen_bs)
        if gen_bs <= 0:
            raise ValueError(f"generation_batch_size must be > 0, got {gen_bs}")
        return gen_bs

    return max(8, int(group_size))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/grpo.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--use_ext", type=str, choices=["true", "false"], default=None)
    parser.add_argument(
        "--generation_batch_size",
        type=int,
        default=None,
        help="Custom generation_batch_size for GRPOConfig (overrides config/default).",
    )
    args = parser.parse_args()

    # 1. 加载并合并 YAML 配置与命令行覆盖项
    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.group_size is not None:
        overrides.setdefault("grpo", {})["group_size"] = args.group_size
    if args.use_ext is not None:
        overrides.setdefault("grpo", {})["use_extension_reward"] = (args.use_ext == "true")
    if args.generation_batch_size is not None:
        overrides.setdefault("grpo", {})["generation_batch_size"] = args.generation_batch_size

    cfg = load_config(args.config, overrides=overrides)
    use_cuda = torch.cuda.is_available()

    # 固定随机种子（rollout 采样与训练均可复现）
    seed = cfg["seed"]
    set_seed(seed, use_cuda)

    model_name = cfg["model"]["name"]
    max_samples = cfg["dataset"]["train_samples"] if use_cuda else cfg["dataset"]["debug_train_samples"]

    g_cfg = cfg["grpo"]
    t_cfg = cfg["training"]
    group_size = g_cfg["group_size"]
    use_ext = g_cfg["use_extension_reward"]
    max_completion_len = (
        g_cfg["max_completion_length"] if use_cuda else g_cfg["debug_max_completion_length"]
    )
    gen_batch_size = resolve_generation_batch_size(cfg, group_size)

    # 2. 创建实验目录并保存 resolved_config.yaml
    exp_name = f"grpo_{'ext' if use_ext else 'std'}_g{group_size}"
    output_dir, _ = setup_run_dir(exp_name, seed, cfg)
    print(f"[GRPO] group_size={group_size}, generation_batch_size={gen_batch_size}")

    # 3. 加载分词器、数据集与奖励函数
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = load_gsm8k_dataset(tokenizer, split="train", max_samples=max_samples)
    reward_funcs = build_grpo_reward_funcs(cfg, tokenizer=tokenizer)

    # 4. 加载模型与 LoRA 配置（自动适配本地 CPU / Kaggle GPU）
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map={"": 0} if use_cuda else None,
    )
    peft_config = LoraConfig(**cfg["lora"])

    # 5. GRPO 训练配置与启动
    training_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_steps=t_cfg["warmup_steps"],
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        num_generations=group_size,
        max_completion_length=max_completion_len,
        beta=g_cfg["beta"],
        temperature=g_cfg["temperature"],
        fp16=use_cuda,
        bf16=False,
        use_cpu=not use_cuda,
        optim=t_cfg["optim"],
        gradient_checkpointing=use_cuda,
        logging_steps=t_cfg["logging_steps"],
        save_steps=t_cfg["save_steps"],
        seed=seed,
        report_to=t_cfg["report_to"],
        generation_batch_size=gen_batch_size,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        callbacks=[JSONLLogger(os.path.join(output_dir, "train_log.jsonl"))],
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    trainer.train()

    if use_cuda:
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"[GRPO] Peak VRAM Usage: {peak_vram:.2f} GB")

    trainer.save_model(output_dir)
    print(f"[GRPO] Saved LoRA adapter to {output_dir}")


if __name__ == "__main__":
    main()