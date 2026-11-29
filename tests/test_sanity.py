import datetime
import json
import os
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


def run_single_step_sanity_check(config_path: str = "configs/base_config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    model_name = cfg["model"]["name"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 使用 float32 做单步数值诊断（避免 CPU/GPU 半精度下微小步长被舍入）
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map={"": 0} if use_cuda else None,
    )
    peft_config = LoraConfig(**cfg["lora"])
    model = get_peft_model(base_model, peft_config).to(device)
    model.train()

    # 1. 更新前快照：分别记录可训练 LoRA 参数与冻结的 Reference(Base) 参数
    lora_before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    ref_before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not p.requires_grad
    }

    assert len(lora_before) > 0, "No trainable LoRA parameters found!"
    assert len(ref_before) > 0, "No frozen Reference parameters found!"

    # 2. 构造单条数学题样本，执行单步前向 + 反向 + 优化器更新
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["training"]["learning_rate"],
    )
    sample_text = "Question: What is 2 + 2?\n<reasoning>2 + 2 = 4.</reasoning>\n<answer>4</answer>"
    inputs = tokenizer(sample_text, return_tensors="pt").to(device)

    optimizer.zero_grad()
    outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss
    loss_value = float(loss.item())
    loss_is_finite = bool(torch.isfinite(loss).item())

    loss.backward()
    optimizer.step()

    # 3. 计算参数变化量
    lora_l2_delta = 0.0
    updated_lora_tensors = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            diff = (p.detach() - lora_before[name]).norm().item()
            lora_l2_delta += diff
            if diff > 0.0:
                updated_lora_tensors += 1

    ref_max_abs_diff = 0.0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            max_diff = (p.detach() - ref_before[name]).abs().max().item()
            if max_diff > ref_max_abs_diff:
                ref_max_abs_diff = max_diff

    checks = {
        "loss_is_finite": loss_is_finite,
        "lora_delta_gt_zero": lora_l2_delta > 0.0,
        "ref_weights_unchanged": ref_max_abs_diff == 0.0,
    }
    all_passed = all(checks.values())

    report = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "device": str(device),
        "learning_rate": cfg["training"]["learning_rate"],
        "loss_value": round(loss_value, 6),
        "lora_total_l2_delta": lora_l2_delta,
        "updated_lora_tensors": f"{updated_lora_tensors}/{len(lora_before)}",
        "ref_max_abs_diff": ref_max_abs_diff,
        "checks": checks,
        "status": "PASS" if all_passed else "FAIL",
    }

    # 4. 将诊断证据存入 results/sanity_checks/
    out_dir = os.path.join("results", "sanity_checks")
    os.makedirs(out_dir, exist_ok=True)
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    for filename in (f"sanity_check_{ts_tag}.json", "sanity_check_latest.json"):
        with open(os.path.join(out_dir, filename), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    assert all_passed, f"Sanity check failed: {checks}"


def test_single_step_update():
    run_single_step_sanity_check()


if __name__ == "__main__":
    run_single_step_sanity_check()
    print("[PASS] Single-step sanity check passed and saved to results/sanity_checks/!")