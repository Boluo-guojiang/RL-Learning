import os
import sys
import torch

# 将 src/ 加入路径以便导入项目模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from rewards import accuracy_reward, format_reward, length_penalty_reward


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """GRPO 组内相对优势归一化：A_i = (r_i - mean) / (std + eps)"""
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - mean) / (std + eps)


def test_missing_answer_and_malformed_format():
    """边界 1 & 2：缺少答案标签、格式错乱、空回复"""
    completions = [
        "Let's calculate 2 + 2 = 4.",                                      # 缺少所有标签（兜底可提取4，但格式为0）
        "<reasoning>2+2=4</reasoning><answer></answer>",                   # 空答案标签
        "<reasoning>broken tag without closing",                           # 标签未闭合
        "",                                                                # 完全空字符串
        "<reasoning>Step by step: 2+2=4</reasoning>\n<answer>4</answer>",  # 标准正确格式
    ]
    gold_answers = ["4"] * len(completions)

    acc_scores = torch.tensor(accuracy_reward(completions, gold_answer=gold_answers), dtype=torch.float32)
    fmt_scores = torch.tensor(format_reward(completions), dtype=torch.float32)

    assert acc_scores.shape == (len(completions),), f"Expected shape {(len(completions),)}, got {acc_scores.shape}"
    assert fmt_scores.shape == (len(completions),), f"Expected shape {(len(completions),)}, got {fmt_scores.shape}"
    assert torch.isfinite(acc_scores).all(), "accuracy_reward contains NaN or Inf"
    assert torch.isfinite(fmt_scores).all(), "format_reward contains NaN or Inf"

    # 格式错乱、空回复必须为 0；标准格式必须 > 0
    assert fmt_scores[0].item() == 0.0
    assert fmt_scores[2].item() == 0.0
    assert fmt_scores[3].item() == 0.0
    assert fmt_scores[4].item() > 0.0
    assert acc_scores[3].item() == 0.0
    assert acc_scores[4].item() == 1.0


def test_overlength_penalty():
    """边界 3：超长回复的长度惩罚单调性与数值合法性"""
    short_resp = "<reasoning>1+1=2</reasoning><answer>2</answer>"
    long_resp = "<reasoning>" + ("step " * 400) + "</reasoning><answer>2</answer>"
    very_long_resp = "<reasoning>" + ("step " * 800) + "</reasoning><answer>2</answer>"

    completions = [short_resp, long_resp, very_long_resp]
    penalties = torch.tensor(length_penalty_reward(completions), dtype=torch.float32)

    assert penalties.shape == (3,)
    assert torch.isfinite(penalties).all(), "length_penalty_reward contains NaN or Inf"
    assert penalties[0].item() == 0.0, f"Short response should have 0 penalty, got {penalties[0].item()}"
    assert penalties[1].item() < 0.0, "Over-length response should receive negative penalty"
    assert penalties[2].item() < penalties[1].item(), "Longer response should receive stronger penalty"


def test_zero_std_group_advantages():
    """边界 4：全对 / 全错导致组内 std=0 时，不能出现 NaN 或 Inf"""
    for case_name, raw_rewards in [
        ("all_correct", [1.2, 1.2, 1.2, 1.2]),
        ("all_wrong", [0.0, 0.0, 0.0, 0.0]),
    ]:
        r = torch.tensor(raw_rewards, dtype=torch.float32)
        assert r.std(unbiased=False).item() == 0.0
        adv = compute_group_advantages(r)

        assert adv.shape == (4,), f"[{case_name}] Unexpected shape: {adv.shape}"
        assert torch.isfinite(adv).all(), f"[{case_name}] Advantage contains NaN/Inf!"
        assert torch.allclose(adv, torch.zeros_like(adv)), f"[{case_name}] Expected all-zero advantages"


def test_mixed_group_advantages():
    """正常组：有对有错时，优势均值应接近 0 且方差合法"""
    r = torch.tensor([1.2, 0.2, 0.0, 1.0], dtype=torch.float32)
    adv = compute_group_advantages(r)

    assert adv.shape == (4,)
    assert torch.isfinite(adv).all()
    assert abs(adv.mean().item()) < 1e-5


if __name__ == "__main__":
    test_missing_answer_and_malformed_format()
    test_overlength_penalty()
    test_zero_std_group_advantages()
    test_mixed_group_advantages()
    print("[PASS] All reward boundary & stability tests passed!")