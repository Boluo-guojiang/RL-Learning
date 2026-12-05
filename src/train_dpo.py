import argparse
import os

import torch
from datasets import Dataset
from peft import LoraConfig
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from data_utils import (
    extract_pred_answer,
    format_gold_response,
    load_gsm8k_dataset,
    answers_match,
)
from exp_utils import JSONLLogger, load_config, setup_run_dir, set_seed


def build_dpo_dataset(
    model,
    tokenizer,
    max_samples: int,
    max_new_tokens: int,
    temperature: float,
    rollout_batch_size: int,
) -> Dataset:
    """批量让 Base 模型先做一遍题，将答错的回复作为 rejected，标准答案作为 chosen。"""
    raw_ds = load_gsm8k_dataset(tokenizer, split="train", max_samples=max_samples)
    pairs = []
    model.eval()

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        total = len(raw_ds)
        total_batches = (total + rollout_batch_size - 1) // rollout_batch_size

        for start in tqdm(
            range(0, total, rollout_batch_size),
            total=total_batches,
            desc="DPO Rollout",
        ):
            end = min(start + rollout_batch_size, total)
            batch = raw_ds.select(range(start, end))
            prompts = list(batch["prompt"])

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
            ).to(model.device)
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            gen_batch = out[:, input_len:]

            for i in range(len(prompts)):
                gen_text = tokenizer.decode(gen_batch[i], skip_special_tokens=True)
                pred_num = extract_pred_answer(gen_text)
                gold_ans = batch["gold_answer"][i]

                # 仅将模型答错的样本作为 rejected；答对的样本不进偏好对（避免反向污染）
                if not answers_match(pred_num, gold_ans):
                    pairs.append({
                        "prompt": prompts[i],
                        "chosen": format_gold_response(batch["raw_answer"][i]),
                        "rejected": gen_text,
                    })
    finally:
        # 确保无论是否发生异常，都恢复分词器默认填充方向供 DPOTrainer 使用
        tokenizer.padding_side = orig_padding_side

    if len(pairs) == 0:
        raise RuntimeError(
            "[DPO] Rollout 全部答对，无法构造偏好对。"
            "请增大 train_samples 或降低 rollout_temperature 后重试。"
        )

    print(f"[DPO] Constructed {len(pairs)} preference pairs from {total} samples.")
    return Dataset.from_list(pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/dpo.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--rollout_batch_size", type=int, default=None)
    args = parser.parse_args()

    # 1. 加载并合并 YAML 配置与命令行覆盖项
    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.beta is not None:
        overrides.setdefault("dpo", {})["beta"] = args.beta
    if args.rollout_batch_size is not None:
        overrides.setdefault("dpo", {})["rollout_batch_size"] = args.rollout_batch_size

    cfg = load_config(args.config, overrides=overrides)
    use_cuda = torch.cuda.is_available()

    # 2. 固定随机种子（确保 Rollout 构造偏好对与训练均可复现）
    seed = cfg["seed"]
    set_seed(seed, use_cuda)

    model_name = cfg["model"]["name"]
    max_samples = (
        cfg["dataset"]["train_samples"]
        if use_cuda
        else cfg["dataset"]["debug_train_samples"]
    )

    d_cfg = cfg["dpo"]
    t_cfg = cfg["training"]
    max_new_tokens = (
        d_cfg["rollout_max_new_tokens"]
        if use_cuda
        else d_cfg["debug_rollout_max_new_tokens"]
    )
    rollout_temp = d_cfg["rollout_temperature"]
    rollout_batch_size = d_cfg.get("rollout_batch_size", 16 if use_cuda else 2)

    # 3. 创建实验目录并保存 resolved_config.yaml
    output_dir, _ = setup_run_dir("dpo", seed, cfg)

    # 4. 加载分词器、模型并构造偏好数据集
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if use_cuda else torch.float32,
        device_map={"": 0} if use_cuda else None,
    )

    dpo_dataset = build_dpo_dataset(
        model=model,
        tokenizer=tokenizer,
        max_samples=max_samples,
        max_new_tokens=max_new_tokens,
        temperature=rollout_temp,
        rollout_batch_size=rollout_batch_size,
    )

    # 5. 配置 LoRA 与 DPOTrainer 并启动训练
    peft_config = LoraConfig(**cfg["lora"])
    training_args = DPOConfig(
        output_dir=output_dir,
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_steps=t_cfg["warmup_steps"],
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        beta=d_cfg["beta"],
        max_length=d_cfg["max_length"],
        fp16=use_cuda,
        bf16=False,
        use_cpu=not use_cuda,
        optim=t_cfg["optim"],
        gradient_checkpointing=use_cuda,
        logging_steps=t_cfg["logging_steps"],
        seed=seed,
        report_to=t_cfg["report_to"],
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dpo_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[JSONLLogger(os.path.join(output_dir, "train_log.jsonl"))],
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    trainer.train()

    if use_cuda:
        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"[DPO] Peak VRAM Usage: {peak_vram:.2f} GB")

    trainer.save_model(output_dir)
    print(f"[DPO] Saved LoRA adapter to {output_dir}")


if __name__ == "__main__":
    main()