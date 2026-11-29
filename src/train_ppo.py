
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from data_utils import (
    MODEL_NAME,
    load_gsm8k_dataset,
    extract_pred_answer,
    check_format,
)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda:0" if USE_CUDA else "cpu")
MAX_SAMPLES = 300 if USE_CUDA else 4
MAX_NEW_TOKENS = 256 if USE_CUDA else 64
CLIP_EPS, KL_COEF, VF_COEF, LR = 0.2, 0.04, 0.5, 5e-5

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if USE_CUDA else torch.float32,
    device_map={"": 0} if USE_CUDA else None,
)
peft_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, peft_config)
if USE_CUDA:
    model.gradient_checkpointing_enable()

# Critic 网络：将模型最后一层隐藏向量映射为标量价值 V(s)
value_head = nn.Linear(model.config.hidden_size, 1).to(DEVICE)
optimizer = torch.optim.AdamW(
    list(model.parameters()) + list(value_head.parameters()), lr=LR
)

#提取序列对数概率与价值估计 log p(y|x)同时取出最后一个 Token 的隐藏状态送入 value_head 得到 V(s)

def get_seq_logprob_and_value(model, value_head, input_ids, prompt_len):
    outputs = model(input_ids=input_ids, output_hidden_states=True)
    # 错位对齐：用第 t-1 个位置的 logits 预测第 t 个位置的真实 token
    logits = outputs.logits[:, prompt_len - 1 : -1, :]
    target_ids = input_ids[:, prompt_len:]

    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    seq_log_prob = token_log_probs.mean(dim=-1)

    last_hidden = outputs.hidden_states[-1][:, -1, :].float()
    value = value_head(last_hidden).squeeze(-1)
    return seq_log_prob, value

ds = load_gsm8k_dataset(tokenizer, split="train", max_samples=MAX_SAMPLES)
if USE_CUDA:
    torch.cuda.reset_peak_memory_stats()

for step, item in enumerate(ds):
    inputs = tokenizer(item["prompt"], return_tensors="pt").to(DEVICE)
    prompt_len = inputs["input_ids"].shape[1]

    model.eval()
    with torch.no_grad():
        full_ids = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
            temperature=0.8, pad_token_id=tokenizer.pad_token_id,
        )
        if full_ids.shape[1] <= prompt_len:
            continue
        old_logp, old_val = get_seq_logprob_and_value(model, value_head, full_ids, prompt_len)

        with model.disable_adapter():
            ref_logp, _ = get_seq_logprob_and_value(model, value_head, full_ids, prompt_len)

        gen_text = tokenizer.decode(full_ids[0][prompt_len:], skip_special_tokens=True)
        pred = extract_pred_answer(gen_text)
        acc = 1.0 if (pred == item["gold_answer"] and item["gold_answer"] != "") else 0.0
        fmt = 0.2 if check_format(gen_text) else 0.0
        reward = torch.tensor([acc + fmt], device=DEVICE)

gen_text = tokenizer.decode(full_ids[0][prompt_len:], skip_special_tokens=True)
pred = extract_pred_answer(gen_text)
acc = 1.0 if (pred == item["gold_answer"] and item["gold_answer"] != "") else 0.0
fmt = 0.2 if check_format(gen_text) else 0.0
reward = torch.tensor([acc + fmt], device=DEVICE)

model.train()
new_logp, new_val = get_seq_logprob_and_value(model, value_head, full_ids, prompt_len)

# 1. KL 惩罚与优势函数
kl = (new_logp - ref_logp).mean()
r_shaped = reward - KL_COEF * kl.detach()
advantage = r_shaped - old_val.detach()

# 2. Clipped Surrogate Policy Loss
ratio = torch.exp(new_logp - old_logp.detach())
surr1 = ratio * advantage
surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * advantage
policy_loss = -torch.min(surr1, surr2).mean()

# 3. Critic Value Loss (MSE)
value_loss = F.mse_loss(new_val, r_shaped)

# 4. 联合反向传播
loss = policy_loss + VF_COEF * value_loss
optimizer.zero_grad()
loss.backward()
optimizer.step()

print(f"[PPO] Step {step+1}/{MAX_SAMPLES} | Reward: {reward.item():.2f} | Loss: {loss.item():.4f} | KL: {kl.item():.4f}")

if USE_CUDA:
    print(f"[PPO] Peak VRAM Usage: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")

model.save_pretrained("./outputs/ppo")