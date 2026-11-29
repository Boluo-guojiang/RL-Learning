import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from data_utils import load_gsm8k_dataset
from exp_utils import load_config, setup_run_dir
from rewards import compute_ppo_reward


def get_seq_logprob_and_value(model, value_head, input_ids, prompt_len):
    """提取生成序列的平均对数概率 log p(y|x)，并用最后一位隐藏状态估计 V(s)"""
    outputs = model(input_ids=input_ids, output_hidden_states=True)
    logits = outputs.logits[:, prompt_len - 1 : -1, :]
    target_ids = input_ids[:, prompt_len:]

    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    seq_log_prob = token_log_probs.mean(dim=-1)

    last_hidden = outputs.hidden_states[-1][:, -1, :].float()
    value = value_head(last_hidden).squeeze(-1)
    return seq_log_prob, value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ppo.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--kl_coef", type=float, default=None)
    args = parser.parse_args()

    # 1. 加载并合并 YAML 配置与命令行覆盖项
    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.kl_coef is not None:
        overrides.setdefault("ppo", {})["kl_coef"] = args.kl_coef

    cfg = load_config(args.config, overrides=overrides)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")

    # 2. 固定随机种子
    seed = cfg["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    model_name = cfg["model"]["name"]
    max_samples = cfg["dataset"]["train_samples"] if use_cuda else cfg["dataset"]["debug_train_samples"]

    p_cfg = cfg["ppo"]
    max_new_tokens = p_cfg["max_new_tokens"] if use_cuda else p_cfg["debug_max_new_tokens"]
    temperature = p_cfg["temperature"]
    clip_eps = p_cfg["clip_eps"]
    kl_coef = p_cfg["kl_coef"]
    vf_coef = p_cfg["vf_coef"]
    lr = cfg["training"]["learning_rate"]

    # 3. 创建实验目录并保存 resolved_config.yaml
    output_dir, _ = setup_run_dir("ppo", seed, cfg)

    # 4. 初始化 Tokenizer、Actor (LoRA) 与 Critic (Value Head)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map={"": 0} if use_cuda else None,
    )
    peft_config = LoraConfig(**cfg["lora"])
    model = get_peft_model(base_model, peft_config)
    if use_cuda:
        model.gradient_checkpointing_enable()

    value_head = nn.Linear(model.config.hidden_size, 1).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(value_head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    # 5. 加载数据集并启动 PPO 训练循环
    ds = load_gsm8k_dataset(tokenizer, split="train", max_samples=max_samples)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    for step, item in enumerate(ds):
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        # Rollout 采样阶段
        model.eval()
        with torch.no_grad():
            full_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=tokenizer.pad_token_id,
            )
            if full_ids.shape[1] <= prompt_len:
                continue

            old_logp, old_val = get_seq_logprob_and_value(model, value_head, full_ids, prompt_len)
            with model.disable_adapter():
                ref_logp, _ = get_seq_logprob_and_value(model, value_head, full_ids, prompt_len)

        # 计算可验证奖励（复用 rewards.py）
        gen_text = tokenizer.decode(full_ids[0][prompt_len:], skip_special_tokens=True)
        reward_val = compute_ppo_reward(gen_text, item["gold_answer"], cfg)
        reward = torch.tensor([reward_val], dtype=torch.float32, device=device)

        # PPO 参数更新阶段
        model.train()
        new_logp, new_val = get_seq_logprob_and_value(model, value_head, full_ids, prompt_len)

        kl = (new_logp - ref_logp).mean()
        r_shaped = reward - kl_coef * kl.detach()
        advantage = r_shaped - old_val.detach()

        ratio = torch.exp(new_logp - old_logp.detach())
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = F.mse_loss(new_val, r_shaped)

        loss = policy_loss + vf_coef * value_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(
            f"[PPO] Step {step + 1}/{max_samples} | "
            f"Reward: {reward.item():.2f} | Loss: {loss.item():.4f} | KL: {kl.item():.4f}"
        )

    if use_cuda:
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"[PPO] Peak VRAM Usage: {peak_vram:.2f} GB")

    model.save_pretrained(output_dir)
    print(f"[PPO] Saved LoRA adapter to {output_dir}")


if __name__ == "__main__":
    main()