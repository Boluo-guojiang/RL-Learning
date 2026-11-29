import re
import torch
from data_utils import (
    MODEL_NAME,
    load_gsm8k_dataset,
    extract_pred_answer,
    format_gold_response,
    check_format,
)
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

# ================= 1. 实验超参数配置 =================
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
USE_EXTENSION_REWARD = True   # False=标准复现(仅结果奖励); True=你的扩展(结果+格式+长度惩罚)
MAX_SAMPLES = 2             # 本地调试可先设为 20，正式实验建议 500~1000
GROUP_SIZE = 4                # 消融实验可对比 4 vs 8 (本地 4GB 显存建议固定为 4)
MAX_COMPLETION_LEN = 192      # 本地192答案明显被提前截断了，云端 16GB 可改为 384 -yy
L_MAX_PENALTY = 120           # 超过此字符/Token阈值开始施加长度惩罚
LAMBDA_LEN = 0.005            # 长度惩罚系数

# ================= 2. 加载与预处理 GSM8K 数据集 =================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

train_dataset = load_gsm8k_dataset(tokenizer, split="train", max_samples=MAX_SAMPLES)

# ================= 3. 定义可验证奖励函数 (Verifiable Rewards) =================
def extract_pred_answer(text: str) -> str:
    match = re.search(r"<answer>\s*([-+]?\d*\.?\d+)\s*</answer>", text)
    if match:
        return match.group(1).strip()
    # 兜底：提取最后一个数字
    nums = re.findall(r"[-+]?\d*\.?\d+", text)
    return nums[-1] if nums else ""

def accuracy_reward(completions, gold_answer, **kwargs):
    """核心结果奖励：答对 +1.0，答错 0.0"""
    rewards = []
    for comp, gold in zip(completions, gold_answer):
        pred = extract_pred_answer(comp)
        rewards.append(1.0 if pred == gold and gold != "" else 0.0)
    return rewards

def format_reward(completions, **kwargs):
    """扩展项1：结构化格式奖励 (+0.2)"""
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    return [0.2 if re.search(pattern, comp, re.DOTALL) else 0.0 for comp in completions]

def length_penalty_reward(completions, **kwargs):
    """扩展项2：抑制小模型思维链冗余的长度惩罚"""
    rewards = []
    for comp in completions:
        token_len = len(tokenizer.encode(comp, add_special_tokens=False))
        overflow = max(0, token_len - L_MAX_PENALTY)
        rewards.append(-LAMBDA_LEN * overflow)
    return rewards

reward_funcs = [accuracy_reward]
if USE_EXTENSION_REWARD:
    reward_funcs.extend([format_reward, length_penalty_reward])

# ================= 4. 4-bit QLoRA 显存压缩配置 =================

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     dtype=torch.bfloat16,
#     device_map={"": 0},   # 关键：强制全部放进 GPU 0，不让 auto 乱分配到 CPU
# )

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ================= 5. GRPO 训练配置与启动 =================
training_args = GRPOConfig(
    output_dir="./outputs/grpo_ext" if USE_EXTENSION_REWARD else "./outputs/grpo_std",
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    bf16=False,
    fp16=False,
    use_cpu=True,
    optim="adamw_torch",
    warmup_steps=2,
    num_train_epochs=1,
    per_device_train_batch_size=1,          # 4GB 显存必须设为 1
    gradient_accumulation_steps=4,          # 与 num_generations 对齐
    num_generations=GROUP_SIZE,
    vllm_max_model_length=256,              #最大化上下文长度？
    max_completion_length=MAX_COMPLETION_LEN,
    beta=0.04,                              # KL 散度惩罚系数
    gradient_checkpointing=True,            # 用计算换显存，防 OOM 核心开关
    logging_steps=5,
    save_steps=100,
    seed=42,
    report_to="none",                       # 改为 "tensorboard" 可直接记录曲线数据
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=reward_funcs,
    args=training_args,
    train_dataset=train_dataset,
    peft_config=peft_config,
)

if __name__ == "__main__":
    # torch.cuda.reset_peak_memory_stats()
    trainer.train()
    # peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    # print(f"Peak VRAM Usage: {peak_vram:.2f} GB")
    trainer.save_model(training_args.output_dir)
