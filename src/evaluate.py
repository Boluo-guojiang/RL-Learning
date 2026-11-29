import argparse
import json
import os
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from data_utils import (
    load_gsm8k_dataset,
    extract_pred_answer,
    check_format,
)
from exp_utils import load_config


def parse_generated_sequence(seq_ids, eos_id, pad_id, max_new_tokens):
    """在首个 EOS 处截断，准确计算真实生成长度与是否被截断"""
    eos_positions = (seq_ids == eos_id).nonzero(as_tuple=True)[0]
    if len(eos_positions) > 0:
        actual_len = int(eos_positions[0].item()) + 1
        is_truncated = False
        clean_ids = seq_ids[:actual_len]
    else:
        if pad_id is not None and pad_id != eos_id:
            non_pad = (seq_ids != pad_id).nonzero(as_tuple=True)[0]
            actual_len = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
        else:
            actual_len = int(seq_ids.shape[0])
        is_truncated = actual_len >= max_new_tokens
        clean_ids = seq_ids[:actual_len]
    return clean_ids, actual_len, is_truncated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    use_cuda = torch.cuda.is_available()

    model_name = cfg["model"]["name"]
    num_samples = args.num_samples or (
        cfg["dataset"]["eval_samples"] if use_cuda else 2
    )
    max_new_tokens = 256 if use_cuda else 64
    batch_size = args.batch_size or (16 if use_cuda else 2)

    # 1. 加载分词器并开启左填充（批量生成必需）
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 2. 加载底座模型与可选 LoRA 权重
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if use_cuda else torch.float32,
        device_map={"": 0} if use_cuda else None,
    )
    if args.adapter_path:
        print(f"[Eval] Loading LoRA adapter from {args.adapter_path} ...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    # 3. 加载 GSM8K 测试集
    eval_ds = load_gsm8k_dataset(tokenizer, split="test", max_samples=num_samples)

    records = []
    correct_cnt = 0
    format_cnt = 0
    trunc_cnt = 0
    total_tokens = 0

    # 4. 按 batch_size 批量推理
    total_batches = (len(eval_ds) + batch_size - 1) // batch_size
    for start in tqdm(range(0, len(eval_ds), batch_size), total=total_batches, desc=f"Evaluating {args.run_name}"):
        batch = eval_ds.select(range(start, min(start + batch_size, len(eval_ds))))
        prompts = list(batch["prompt"])

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_batch = outputs[:, input_len:]

        for i in range(len(prompts)):
            clean_ids, token_len, is_truncated = parse_generated_sequence(
                gen_batch[i],
                eos_id=tokenizer.eos_token_id,
                pad_id=tokenizer.pad_token_id,
                max_new_tokens=max_new_tokens,
            )
            gen_text = tokenizer.decode(clean_ids, skip_special_tokens=True)
            gold = batch["gold_answer"][i]
            pred = extract_pred_answer(gen_text)

            is_correct = (pred == gold)
            is_format_ok = check_format(gen_text)

            correct_cnt += int(is_correct)
            format_cnt += int(is_format_ok)
            trunc_cnt += int(is_truncated)
            total_tokens += token_len

            records.append({
                "question": batch["question"][i],
                "gold": gold,
                "pred": pred,
                "is_correct": is_correct,
                "is_format_ok": is_format_ok,
                "is_truncated": is_truncated,
                "token_length": token_len,
                "response": gen_text,
            })

    n = len(records)
    summary = {
        "run_name": args.run_name,
        "adapter_path": args.adapter_path,
        "num_samples": n,
        "batch_size": batch_size,
        "pass_at_1": round(correct_cnt / n * 100, 2) if n else 0.0,
        "format_rate": round(format_cnt / n * 100, 2) if n else 0.0,
        "truncation_rate": round(trunc_cnt / n * 100, 2) if n else 0.0,
        "avg_token_length": round(total_tokens / n, 2) if n else 0.0,
    }

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    os.makedirs("results/metrics", exist_ok=True)
    out_path = os.path.join("results/metrics", f"{args.run_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2, ensure_ascii=False)
    print(f"[Eval] Saved to {out_path}")


if __name__ == "__main__":
    main()