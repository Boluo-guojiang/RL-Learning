import argparse
import json
import os
import re
import sys
from collections import Counter

import torch

# Windows 控制台可能是 cp1252/GBK，统一 stdout 编码，避免打印含 Unicode 的评测结果时报错
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from data_utils import (
    load_gsm8k_dataset,
    extract_pred_answer,
    check_format,
    answers_match,
)
from exp_utils import load_config, set_seed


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


def majority_vote(preds):
    """多数投票；平票时取先出现者（确定性，便于复现）"""
    if not preds:
        return ""
    counts = Counter(preds)
    best = max(counts.values())
    for p in preds:
        if counts[p] == best:
            return p
    return preds[0]


def detect_repetition(tokens, n=4):
    """检测 n-gram 重复：任一 n-gram 出现 ≥2 次即视为退化输出（O(L) 实现）"""
    if len(tokens) < 2 * n:
        return False
    grams = set()
    for i in range(len(tokens) - n + 1):
        g = tuple(tokens[i : i + n])
        if g in grams:
            return True
        grams.add(g)
    return False


def split_reasoning_answer(text, tokenizer):
    """按 <reasoning>/<answer> 标签拆分并分别统计 token 数；无标签时全部计为 reasoning"""
    m = re.search(r"<reasoning>(.*?)</reasoning>\s*<answer>(.*?)</answer>", text, re.DOTALL)
    if not m:
        return len(tokenizer.encode(text, add_special_tokens=False)), 0
    r_tok = len(tokenizer.encode(m.group(1), add_special_tokens=False))
    a_tok = len(tokenizer.encode(m.group(2), add_special_tokens=False))
    return r_tok, a_tok


def generate_and_parse(model, tokenizer, prompts, max_new_tokens, do_sample, temperature):
    """批量生成并按 EOS/pad 解析。返回 (texts, token_lens, is_truncateds, clean_ids,
    full_outputs, attention_mask, input_len)，供主循环与 KL 计算复用。"""
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    gen_batch = outputs[:, input_len:]
    texts, token_lens, is_truncateds, clean_ids_list = [], [], [], []
    for i in range(gen_batch.shape[0]):
        clean_ids, token_len, is_truncated = parse_generated_sequence(
            gen_batch[i],
            eos_id=tokenizer.eos_token_id,
            pad_id=tokenizer.pad_token_id,
            max_new_tokens=max_new_tokens,
        )
        texts.append(tokenizer.decode(clean_ids, skip_special_tokens=True))
        token_lens.append(token_len)
        is_truncateds.append(is_truncated)
        clean_ids_list.append(clean_ids)

    return texts, token_lens, is_truncateds, clean_ids_list, outputs, inputs["attention_mask"], input_len


def compute_batch_kl(model, full_ids, input_mask, gen_lengths, input_len):
    """评测输出的 per-token KL(π_θ ‖ π_ref) 均值（token 加权）。
    未加载 adapter 的模型（无 disable_adapter）返回 0。gen_lengths: 每行有效生成 token 数。"""
    if not hasattr(model, "disable_adapter"):
        return 0.0, 0

    gen_mask = torch.zeros_like(full_ids[:, input_len:], dtype=torch.long)
    for i, l in enumerate(gen_lengths):
        gen_mask[i, :l] = 1
    full_mask = torch.cat([input_mask, gen_mask], dim=1)

    def _per_token_logp(logits):
        logits_gen = logits[:, input_len - 1 : -1, :]
        targets = full_ids[:, input_len:]
        lp = F.log_softmax(logits_gen.float(), dim=-1)
        return lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        out = model(input_ids=full_ids, attention_mask=full_mask)
        logp_theta = _per_token_logp(out.logits)
        with model.disable_adapter():
            out_ref = model(input_ids=full_ids, attention_mask=full_mask)
        logp_ref = _per_token_logp(out_ref.logits)

    kl = (logp_theta - logp_ref) * gen_mask
    n_valid = gen_mask.sum().item()
    return (kl.sum() / max(n_valid, 1)).item(), n_valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument(
        "--max_new_tokens", type=int, default=None,
        help="覆盖 config 中的 eval.max_new_tokens（应与训练时的生成长度一致）",
    )
    parser.add_argument(
        "--sample_k", type=int, default=None,
        help="覆盖 config 中的 eval.sample_k；0 表示关闭采样评测",
    )
    parser.add_argument(
        "--sample_temperature", type=float, default=None,
        help="覆盖 config 中的 eval.sample_temperature",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    use_cuda = torch.cuda.is_available()

    # 固定随机种子（贪心解码本身确定，但保持与训练一致的可复现约定）
    set_seed(cfg["seed"], use_cuda)

    model_name = cfg["model"]["name"]
    num_samples = args.num_samples or (
        cfg["dataset"]["eval_samples"] if use_cuda else 2
    )
    e_cfg = cfg["eval"]
    max_new_tokens = (
        args.max_new_tokens if args.max_new_tokens is not None
        else e_cfg["max_new_tokens"]
    )
    batch_size = args.batch_size or (16 if use_cuda else 2)
    sample_k = args.sample_k if args.sample_k is not None else e_cfg.get("sample_k", 0)
    sample_temperature = (
        args.sample_temperature if args.sample_temperature is not None
        else e_cfg.get("sample_temperature", 0.8)
    )
    sample_batch_size = e_cfg.get("sample_batch_size", 8)
    measure_kl = e_cfg.get("measure_kl", True) and args.adapter_path is not None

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
    empty_cnt = 0
    rep_cnt = 0
    total_tokens = 0
    total_r_tok = 0
    total_a_tok = 0
    kl_sum = 0.0
    kl_tokens = 0

    # 4a. 贪心解码评测（Pass@1，可复现）+ per-token KL + 退化指标
    total_batches = (len(eval_ds) + batch_size - 1) // batch_size
    for start in tqdm(range(0, len(eval_ds), batch_size), total=total_batches, desc=f"Evaluating {args.run_name} (greedy)"):
        batch = eval_ds.select(range(start, min(start + batch_size, len(eval_ds))))
        prompts = list(batch["prompt"])

        texts, token_lens, is_truncateds, clean_ids_list, outputs, attn_mask, input_len = generate_and_parse(
            model, tokenizer, prompts, max_new_tokens, do_sample=False, temperature=None
        )

        if measure_kl:
            kl_val, kl_n = compute_batch_kl(model, outputs, attn_mask, token_lens, input_len)
            kl_sum += kl_val * kl_n
            kl_tokens += kl_n

        for i in range(len(prompts)):
            gen_text = texts[i]
            token_len = token_lens[i]
            is_truncated = is_truncateds[i]
            gold = batch["gold_answer"][i]
            pred = extract_pred_answer(gen_text)

            is_correct = answers_match(pred, gold)
            is_format_ok = check_format(gen_text)
            is_repetitive = detect_repetition(clean_ids_list[i].tolist())
            r_tok, a_tok = split_reasoning_answer(gen_text, tokenizer)

            correct_cnt += int(is_correct)
            format_cnt += int(is_format_ok)
            trunc_cnt += int(is_truncated)
            empty_cnt += int(pred == "")
            rep_cnt += int(is_repetitive)
            total_tokens += token_len
            total_r_tok += r_tok
            total_a_tok += a_tok

            records.append({
                "question": batch["question"][i],
                "gold": gold,
                "pred": pred,
                "is_correct": is_correct,
                "is_format_ok": is_format_ok,
                "is_truncated": is_truncated,
                "is_repetitive": is_repetitive,
                "token_length": token_len,
                "reasoning_tokens": r_tok,
                "answer_tokens": a_tok,
                "response": gen_text,
            })

    n = len(records)
    # 贪心 2×2 联合分布（检测「扔标签换准确率」的捷径行为）
    g_cf = sum(1 for r in records if r["is_correct"] and r["is_format_ok"])
    g_cnf = sum(1 for r in records if r["is_correct"] and not r["is_format_ok"])
    g_wf = sum(1 for r in records if not r["is_correct"] and r["is_format_ok"])
    g_wnf = sum(1 for r in records if not r["is_correct"] and not r["is_format_ok"])

    summary = {
        "run_name": args.run_name,
        "adapter_path": args.adapter_path,
        "num_samples": n,
        "batch_size": batch_size,
        "pass_at_1": round(correct_cnt / n * 100, 2) if n else 0.0,
        "format_rate": round(format_cnt / n * 100, 2) if n else 0.0,
        "truncation_rate": round(trunc_cnt / n * 100, 2) if n else 0.0,
        "avg_token_length": round(total_tokens / n, 2) if n else 0.0,
        # 新增：对齐健康 / 退化诊断指标
        "mean_per_token_kl": round(kl_sum / kl_tokens, 4) if kl_tokens else None,
        "empty_answer_rate": round(empty_cnt / n * 100, 2) if n else 0.0,
        "repetition_rate": round(rep_cnt / n * 100, 2) if n else 0.0,
        "avg_reasoning_tokens": round(total_r_tok / n, 2) if n else 0.0,
        "avg_answer_tokens": round(total_a_tok / n, 2) if n else 0.0,
        "acc_given_format": round(g_cf / max(g_cf + g_wf, 1) * 100, 2),
        "acc_given_no_format": round(g_cnf / max(g_cnf + g_wnf, 1) * 100, 2),
        "n_correct_format": g_cf,
        "n_correct_no_format": g_cnf,
        "n_wrong_format": g_wf,
        "n_wrong_no_format": g_wnf,
    }

    # 4b. 采样评测（训练温度）：pass@1(sampled) / pass@k / majority@k / 条件准确率 / 退化率
    sampled_summary = None
    sampled_records = []
    if sample_k > 0:
        n_questions = len(eval_ds)
        per_question = [{"samples": []} for _ in range(n_questions)]
        pairs = [(qi, s) for qi in range(n_questions) for s in range(sample_k)]
        total_chunks = (len(pairs) + sample_batch_size - 1) // sample_batch_size

        for chunk_start in tqdm(range(0, len(pairs), sample_batch_size), total=total_chunks,
                                desc=f"Evaluating {args.run_name} (sampled k={sample_k})"):
            chunk = pairs[chunk_start : chunk_start + sample_batch_size]
            prompts = [eval_ds[qi]["prompt"] for qi, _ in chunk]

            texts, token_lens, is_truncateds, clean_ids_list, _, _, _ = generate_and_parse(
                model, tokenizer, prompts, max_new_tokens,
                do_sample=True, temperature=sample_temperature,
            )

            for j, (qi, _) in enumerate(chunk):
                gen_text = texts[j]
                gold = eval_ds[qi]["gold_answer"]
                pred = extract_pred_answer(gen_text)
                per_question[qi]["samples"].append({
                    "pred": pred,
                    "is_correct": answers_match(pred, gold),
                    "is_format_ok": check_format(gen_text),
                    "is_truncated": is_truncateds[j],
                    "is_repetitive": detect_repetition(clean_ids_list[j].tolist()),
                    "token_length": token_lens[j],
                })

        q_pass1 = q_passk = q_maj = 0
        s_cf = s_cnf = s_wf = s_wnf = 0
        s_empty = s_rep = s_trunc = 0
        s_tokens = 0
        s_total = 0
        for qi in range(n_questions):
            samples = per_question[qi]["samples"]
            gold = eval_ds[qi]["gold_answer"]
            preds = [x["pred"] for x in samples]
            maj_pred = majority_vote(preds)
            maj_ok = answers_match(maj_pred, gold)

            q_pass1 += int(samples[0]["is_correct"])
            q_passk += int(any(x["is_correct"] for x in samples))
            q_maj += int(maj_ok)

            for x in samples:
                s_total += 1
                if x["is_correct"] and x["is_format_ok"]:
                    s_cf += 1
                elif x["is_correct"]:
                    s_cnf += 1
                elif x["is_format_ok"]:
                    s_wf += 1
                else:
                    s_wnf += 1
                s_empty += int(x["pred"] == "")
                s_rep += int(x["is_repetitive"])
                s_trunc += int(x["is_truncated"])
                s_tokens += x["token_length"]

            sampled_records.append({
                "question": eval_ds[qi]["question"],
                "gold": gold,
                "majority_pred": maj_pred,
                "majority_correct": maj_ok,
                "samples": samples,
            })

        sampled_summary = {
            "sample_k": sample_k,
            "sample_temperature": sample_temperature,
            "num_questions": n_questions,
            "pass_at_1_sampled": round(q_pass1 / n_questions * 100, 2),
            "pass_at_k": round(q_passk / n_questions * 100, 2),
            "majority_at_k": round(q_maj / n_questions * 100, 2),
            "format_rate_sampled": round((s_cf + s_wf) / s_total * 100, 2),
            "acc_given_format": round(s_cf / max(s_cf + s_wf, 1) * 100, 2),
            "acc_given_no_format": round(s_cnf / max(s_cnf + s_wnf, 1) * 100, 2),
            "n_correct_format": s_cf,
            "n_correct_no_format": s_cnf,
            "n_wrong_format": s_wf,
            "n_wrong_no_format": s_wnf,
            "empty_answer_rate": round(s_empty / s_total * 100, 2),
            "repetition_rate": round(s_rep / s_total * 100, 2),
            "truncation_rate_sampled": round(s_trunc / s_total * 100, 2),
            "avg_token_length_sampled": round(s_tokens / s_total, 2),
        }

    print("\n=== Evaluation Summary (greedy) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if sampled_summary is not None:
        print("\n=== Evaluation Summary (sampled) ===")
        print(json.dumps(sampled_summary, indent=2, ensure_ascii=False))

    os.makedirs("results/metrics", exist_ok=True)
    out_path = os.path.join("results/metrics", f"{args.run_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"summary": summary, "sampled_summary": sampled_summary,
             "records": records, "sampled_records": sampled_records},
            f, indent=2, ensure_ascii=False,
        )
    print(f"[Eval] Saved to {out_path}")


if __name__ == "__main__":
    main()
