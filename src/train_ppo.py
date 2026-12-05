import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.optimization import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from data_utils import load_gsm8k_dataset
from exp_utils import load_config, setup_run_dir, set_seed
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


def compute_shaped_reward_and_advantage(new_logp, ref_logp, reward, old_val, kl_coef, normalize=True):
    """r_shaped = r - β·KL(π_θ, π_ref)；advantage = normalize(r_shaped - V_old)。
    KL 项保留梯度（不 detach）：-β·KL 的梯度会把策略拉回参考模型。"""
    kl = new_logp - ref_logp
    r_shaped = reward - kl_coef * kl
    advantage = r_shaped - old_val
    if normalize:
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    return advantage, r_shaped, kl


def compute_ppo_losses(new_logp, old_logp, new_val, advantage, r_shaped, clip_eps, vf_coef):
    """clipped surrogate + value loss（纯函数，便于单测）。
    同一批轨迹被多次更新时 clip 才会真正生效；value 回归目标使用 detach 后的
    r_shaped，防止 KL 梯度二次传播进 value head。"""
    ratio = torch.exp(new_logp - old_logp)
    surr1 = ratio * advantage
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = F.mse_loss(new_val, r_shaped.detach())
    return policy_loss + vf_coef * value_loss, policy_loss, value_loss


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
    set_seed(seed, use_cuda)

    model_name = cfg["model"]["name"]
    max_samples = cfg["dataset"]["train_samples"] if use_cuda else cfg["dataset"]["debug_train_samples"]

    p_cfg = cfg["ppo"]
    t_cfg = cfg["training"]
    max_new_tokens = p_cfg["max_new_tokens"] if use_cuda else p_cfg["debug_max_new_tokens"]
    temperature = p_cfg["temperature"]
    clip_eps = p_cfg["clip_eps"]
    kl_coef = p_cfg["kl_coef"]
    vf_coef = p_cfg["vf_coef"]
    rollout_batch_size = p_cfg.get("rollout_batch_size", 4)
    ppo_epochs = p_cfg.get("ppo_epochs", 2)
    mini_batch_size = p_cfg.get("mini_batch_size", 2)
    lr = t_cfg["learning_rate"]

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

    # 全程 eval 模式做前向：关闭 LoRA dropout，避免 old/new logp 因 dropout 噪声产生伪 ratio
    model.eval()

    # 已知结构限制（暂不修改）：
    # - value head 只读 last hidden 的标量 V(s)；advantage 为整轨迹 MC 回报，无 GAE、无 token 级归因；
    # - logp 为序列均值（非 per-token）。PPO 学不到「哪一步推理错了」，只能学整体答案分布偏移。
    value_head = nn.Linear(model.config.hidden_size, 1).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(value_head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    # 5. 加载数据集：每批收集 rollout_batch_size 条轨迹 → ppo_epochs 轮 mini-batch 更新
    items = list(load_gsm8k_dataset(tokenizer, split="train", max_samples=max_samples))
    num_updates = ((len(items) + rollout_batch_size - 1) // rollout_batch_size) * ppo_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(t_cfg["warmup_steps"], num_updates),
        num_training_steps=max(num_updates, 1),
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    global_step = 0
    for batch_start in range(0, len(items), rollout_batch_size):
        batch_items = items[batch_start : batch_start + rollout_batch_size]

        # ---- Rollout 采样阶段：冻结 old_logp / ref_logp / V_old / reward ----
        trajectories = []
        with torch.no_grad():
            for item in batch_items:
                inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
                prompt_len = inputs["input_ids"].shape[1]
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

                trajectories.append({
                    "full_ids": full_ids,
                    "prompt_len": prompt_len,
                    "old_logp": old_logp.detach(),
                    "ref_logp": ref_logp.detach(),
                    "old_val": old_val.detach(),
                    "reward": torch.tensor([reward_val], dtype=torch.float32, device=device),
                })

        if not trajectories:
            continue

        # ---- PPO 参数更新阶段：同一批轨迹更新 ppo_epochs 轮，clip 在此真正生效 ----
        for _epoch in range(ppo_epochs):
            new_logps, new_vals = [], []
            for t in trajectories:
                new_logp, new_val = get_seq_logprob_and_value(
                    model, value_head, t["full_ids"], t["prompt_len"]
                )
                new_logps.append(new_logp)
                new_vals.append(new_val)

            new_logp = torch.stack(new_logps).squeeze(-1)   # (N,)
            new_val = torch.stack(new_vals).squeeze(-1)     # (N,)
            old_logp = torch.stack([t["old_logp"] for t in trajectories]).squeeze(-1)
            ref_logp = torch.stack([t["ref_logp"] for t in trajectories]).squeeze(-1)
            old_val = torch.stack([t["old_val"] for t in trajectories]).squeeze(-1)
            reward = torch.stack([t["reward"] for t in trajectories]).squeeze(-1)

            # advantage 在整批上归一化后再切 mini-batch（标准 PPO 做法）
            advantage, r_shaped, kl = compute_shaped_reward_and_advantage(
                new_logp, ref_logp, reward, old_val, kl_coef, normalize=True
            )

            order = torch.randperm(len(trajectories))
            for mb_start in range(0, len(trajectories), mini_batch_size):
                idx = order[mb_start : mb_start + mini_batch_size]
                loss, policy_loss, value_loss = compute_ppo_losses(
                    new_logp[idx], old_logp[idx], new_val[idx],
                    advantage[idx], r_shaped[idx], clip_eps, vf_coef,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                global_step += 1

        print(
            f"[PPO] Update {batch_start // rollout_batch_size + 1} | "
            f"Reward: {reward.mean().item():.2f} | Loss: {loss.item():.4f} | KL: {kl.mean().item():.4f}"
        )

        # 训练曲线落盘（供 plot_new_metrics.py 绘制 reward/KL 曲线）
        with open(os.path.join(output_dir, "train_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "step": global_step,
                "reward_mean": reward.mean().item(),
                "kl": kl.mean().item(),
                "policy_loss": policy_loss.item(),
                "value_loss": value_loss.item(),
                "lr": scheduler.get_last_lr()[0],
            }, ensure_ascii=False) + "\n")

    if use_cuda:
        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"[PPO] Peak VRAM Usage: {peak_vram:.2f} GB")

    # 6. 保存 LoRA adapter 与 value head（value head 不随 PeftModel 保存，需单独落盘）
    model.save_pretrained(output_dir)
    torch.save(
        {"value_head": value_head.state_dict(), "optimizer": optimizer.state_dict()},
        os.path.join(output_dir, "value_head.pt"),
    )
    print(f"[PPO] Saved LoRA adapter and value head to {output_dir}")


if __name__ == "__main__":
    main()
