from functools import partial
from data_utils import extract_pred_answer, check_format, answers_match


def _extract_text(completion) -> str:
    """兼容纯字符串和 trl 对话格式（list[dict]）"""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and len(completion) > 0 and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return str(completion)


def accuracy_reward(completions, gold_answer, weight: float = 1.0, **kwargs) -> list[float]:
    """可验证数学答案奖励：提取数值后按数值容差比对（兼容 4.0/4、千分位等写法）"""
    rewards = []
    for comp, gold in zip(completions, gold_answer):
        text = _extract_text(comp)
        pred = extract_pred_answer(text)
        is_correct = answers_match(pred, str(gold))
        rewards.append(weight if is_correct else 0.0)
    return rewards


def format_reward(completions, weight: float = 0.2, **kwargs) -> list[float]:
    """格式合规奖励：严格满足 <reasoning>...</reasoning><answer>...</answer>"""
    rewards = []
    for comp in completions:
        text = _extract_text(comp)
        rewards.append(weight if check_format(text) else 0.0)
    return rewards


def length_penalty_reward(
    completions,
    l_max: int = 200,
    lambda_len: float = 0.001,
    tokenizer=None,
    **kwargs,
) -> list[float]:
    """超长惩罚：超出 l_max 部分按 -lambda_len * (length - l_max) 线性扣分"""
    penalties = []
    for comp in completions:
        text = _extract_text(comp)
        if tokenizer is not None:
            length = len(tokenizer.encode(text, add_special_tokens=False))
        else:
            # 无 tokenizer 时（如单元测试）按词数估算
            length = len(text.split())
        excess = max(0, length - l_max)
        penalties.append(-lambda_len * excess)
    return penalties


def build_grpo_reward_funcs(cfg: dict, tokenizer=None) -> list:
    """
    根据 configs/grpo.yaml 自动组装 GRPOTrainer 所需的 reward_funcs 列表：
    - use_extension_reward=False: 仅 [accuracy_reward]（标准复现）
    - use_extension_reward=True:  [accuracy_reward, format_reward, length_penalty_reward]（扩展版）
    """
    g_cfg = cfg["grpo"]
    w_acc = g_cfg["reward_weights"]["accuracy"]
    w_fmt = g_cfg["reward_weights"]["format"]
    l_max = g_cfg["length_penalty"]["l_max"]
    lambda_len = g_cfg["length_penalty"]["lambda_len"]

    acc_fn = partial(accuracy_reward, weight=w_acc)
    acc_fn.__name__ = "accuracy_reward"
    funcs = [acc_fn]

    if g_cfg.get("use_extension_reward", True):
        fmt_fn = partial(format_reward, weight=w_fmt)
        fmt_fn.__name__ = "format_reward"

        len_fn = partial(
            length_penalty_reward,
            l_max=l_max,
            lambda_len=lambda_len,
            tokenizer=tokenizer,
        )
        len_fn.__name__ = "length_penalty_reward"

        funcs.extend([fmt_fn, len_fn])

    return funcs


def compute_ppo_reward(response: str, gold_answer: str, cfg: dict) -> float:
    """供 train_ppo.py 单条 Rollout 实时打分"""
    w_acc = cfg["ppo"]["reward_weights"]["accuracy"]
    w_fmt = cfg["ppo"]["reward_weights"]["format"]
    acc = accuracy_reward([response], [gold_answer], weight=w_acc)[0]
    fmt = format_reward([response], weight=w_fmt)[0]
    return acc + fmt