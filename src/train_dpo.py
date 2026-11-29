import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer
from data_utils import (
    MODEL_NAME,
    load_gsm8k_dataset,
    extract_pred_answer,
    format_gold_response,
)

USE_CUDA = torch.cuda.is_available()
MAX_SAMPLES = 4
MAX_NEW_TOKENS = 64

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if USE_CUDA else torch.float32,
    device_map={"": 0} if USE_CUDA else None,
)

# preferred: calculate to generate "rejected"

def build_dpo_dataset(model, max_samples):
    # 直接复用 data_utils.py 的统一加载函数
    raw_ds = load_gsm8k_dataset(tokenizer, split="train", max_samples=max_samples)
    pairs = []
    model.eval()

    for item in raw_ds:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.8,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred_num = extract_pred_answer(gen_text)

        # 只要模型算错了，就构成一条高质量的 (chosen, rejected) 偏好对
        if pred_num != item["gold_answer"] or len(pairs) == 0:
            pairs.append({
                "prompt": item["prompt"],
                "chosen": format_gold_response(item["raw_answer"]),
                "rejected": gen_text,
            })

    print(f"[DPO] Constructed {len(pairs)} preference pairs.")
    return Dataset.from_list(pairs)

dpo_dataset = build_dpo_dataset(model, MAX_SAMPLES)

#lora

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

#train

training_args = DPOConfig(
    output_dir="./outputs/dpo",
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_steps=2,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    beta=0.1,                         # DPO 核心超参数：KL 约束强度
    max_length=512,                   # prompt + response 总长度上限
    fp16=USE_CUDA,
    use_cpu=not USE_CUDA,
    optim="adamw_torch",
    gradient_checkpointing=USE_CUDA,
    logging_steps=5,
    seed=42,
    report_to="none",
)

trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dpo_dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

if USE_CUDA:
    torch.cuda.reset_peak_memory_stats()

trainer.train()

if USE_CUDA:
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[DPO] Peak VRAM Usage: {peak_vram:.2f} GB")

trainer.save_model(training_args.output_dir)