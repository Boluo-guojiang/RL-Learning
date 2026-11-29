import argparse
import json
import os
import torch
import yaml
from _pytest.assertion import truncate
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from data_utils import (
    load_gsm8k_dataset,
    extract_pred_answer,
    check_format,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA 权重目录，不传则评测 Base 模型")
    parser.add_argument("--run_name", type=str, required=True, help="例如 base / dpo_seed42 / grpo_ext_g4_seed42")
    parser.add_argument("--num_samples", type=int, default=None, help="覆盖配置中的评测样本数")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    use_cuda = torch.cuda.is_available()
    model_name = cfg["model"]["name"]
    num_samples = args.num_samples or (cfg["dataset"]["eval_samples"] if use_cuda else 10)
    max_new_tokens = cfg["eval"]["max_new_tokens"] if use_cuda else 64
    do_sample = cfg["eval"]["do_sample"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map={"": 0} if use_cuda else None,
    )
    if args.adapter_path:
        print(f"[Eval] Loading LoRA adapter from {args.adapter_path} ...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    test_ds = load_gsm8k_dataset(tokenizer, split="test", max_samples=num_samples)

    correct, format_ok, truncated,total_tokens = 0, 0, 0, 0
    records = []

    for item in tqdm(test_ds, desc=f"Evaluating {args.run_name}"):
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=tokenizer.pad_token_id,
            )

        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(gen_ids, skip_special_tokens=True)

        gold = item["gold_answer"]
        pred = extract_pred_answer(response)
        is_correct = (pred == gold and gold != "")
        is_fmt = check_format(response)
        tok_len = len(gen_ids)
        # 新增：判断是否因达到最大长度上限而被强行截断
        is_truncated = (tok_len >= max_new_tokens) and (
                tok_len > 0 and gen_ids[-1].item() != tokenizer.eos_token_id
        )

        correct += int(is_correct)
        format_ok += int(is_fmt)
        total_tokens += tok_len

        records.append({
            "question": item["question"],
            "gold": gold,
            "pred": pred,
            "is_correct": is_correct,
            "is_format_ok": is_fmt,
            "is_truncated": is_truncated,  # 新增单条记录
            "token_length": tok_len,
            "response": response,
        })

    summary = {
        "run_name": args.run_name,
        "adapter_path": args.adapter_path,
        "num_samples": num_samples,
        "pass_at_1": round(correct / num_samples * 100, 2),
        "format_rate": round(format_ok / num_samples * 100, 2),
        "truncation_rate": round(truncated / num_samples * 100, 2),  # 新增截断率 (%)
        "avg_token_length": round(total_tokens / num_samples, 2),
    }

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    os.makedirs("results/metrics", exist_ok=True)
    out_file = os.path.join("results/metrics", f"{args.run_name}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2, ensure_ascii=False)
    print(f"[Eval] Saved to {out_file}")


if __name__ == "__main__":
    main()