import re
from datasets import load_dataset

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "You are a concise math solver. "
    "Show brief calculation steps inside <reasoning>...</reasoning> "
    "and output ONLY the final number inside <answer>...</answer>."
)

def extract_gold_answer(text: str) -> str:
    """从 GSM8K 标准答案中提取 '#### ' 后的数值"""
    match = re.search(r"####\s*([-+]?\d*\.?\d+)", text)
    return match.group(1).strip() if match else ""

def extract_pred_answer(text: str) -> str:
    """从模型输出中提取 <answer> 标签内的数值，无标签时兜底提取最后一个数字"""
    match = re.search(r"<answer>\s*([-+]?\d*\.?\d+)\s*</answer>", text)
    if match:
        return match.group(1).strip()
    nums = re.findall(r"[-+]?\d*\.?\d+", text)
    return nums[-1] if nums else ""

def format_gold_response(answer_text: str) -> str:
    """将 GSM8K 标准答案格式化为 <reasoning> + <answer>（供 DPO 正样本使用）"""
    parts = answer_text.split("####")
    reasoning = parts[0].strip()
    ans = parts[1].strip() if len(parts) > 1 else ""
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<answer>{ans}</answer>"

def check_format(text: str) -> bool:
    """检查模型输出是否严格符合格式要求"""
    return bool(re.search(r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>", text, re.DOTALL))

def load_gsm8k_dataset(tokenizer, split: str = "train", max_samples: int = None):
    """
    统一加载并格式化 GSM8K 数据集，直接兼容 GRPO、PPO、DPO 和 Evaluate。
    返回字段包含: prompt, question, gold_answer, raw_answer
    """
    split_str = f"{split}[:{max_samples}]" if max_samples is not None else split
    ds = load_dataset("openai/gsm8k", "main", split=split_str)

    def format_fn(example):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["question"]},
        ]
        prompt_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return {
            "prompt": prompt_str,
            "question": example["question"],
            "gold_answer": extract_gold_answer(example["answer"]),
            "raw_answer": example["answer"],
        }

    return ds.map(format_fn, remove_columns=ds.column_names)