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

# 匹配整数/小数，支持千分位（如 1,200）与正负号；避免旧正则把 "1,000" 拆成 "1" 和 "000"
_NUMBER_PATTERN = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


def extract_pred_answer(text: str) -> str:
    """从模型输出中提取 <answer> 标签内的数值，无标签时兜底提取最后一个数字"""
    match = re.search(rf"<answer>\s*({_NUMBER_PATTERN})\s*</answer>", text)
    if match:
        return match.group(1).strip()
    nums = re.findall(_NUMBER_PATTERN, text)
    return nums[-1] if nums else ""


def answers_match(pred: str, gold: str, rtol: float = 1e-6) -> bool:
    """数值容差比较：'4.0'=='4'、'7.50'=='7.5'、'1,200'=='1200' 均判对。
    无法解析为数字时退化为字符串比较；空 gold 视为无效标注，直接判错。"""
    gold = gold.strip()
    if not gold:
        return False

    def _to_float(s: str):
        s = s.strip().replace(",", "").replace(" ", "")
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    g, p = _to_float(gold), _to_float(pred)
    if g is None or p is None:
        return pred.strip() == gold
    return abs(p - g) <= rtol * max(1.0, abs(g))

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