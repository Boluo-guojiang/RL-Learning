import glob
import json
import os
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
})

# 锚定脚本位置解析路径（原 "../results/metrics" 相对 CWD，从仓库根目录运行时会解析到仓库外）
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_DIR = os.path.join(_ROOT_DIR, "results", "metrics")
FIGURES_DIR = os.path.join(_ROOT_DIR, "results", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# (匹配前缀, 图表显示名) —— 自动聚合前缀下所有 *_seed*.json 或单文件
METHODS = [
    ("base", "Base\n(Zero-shot)"),
    ("dpo", "DPO\n(Offline)"),
    ("ppo", "PPO\n(Online+Critic)"),
    ("grpo_std_g8", "GRPO\n(Std, G=8)"),
    ("grpo_ext_g4", "GRPO-Ext\n(Ours, G=4)"),
    ("grpo_ext_g8", "GRPO-Ext\n(Ours, G=8)"),
]


def load_aggregated_metrics():
    """按方法前缀聚合多种子结果，返回均值与标准差"""
    results = []
    for prefix, label in METHODS:
        # 同时兼容 prefix.json 和 prefix_seed*.json
        files = sorted(glob.glob(os.path.join(METRICS_DIR, f"{prefix}_seed*.json")))
        single = os.path.join(METRICS_DIR, f"{prefix}.json")
        if os.path.exists(single):
            files.append(single)
        if not files:
            continue

        accs, fmts, lens, truncs = [], [], [], []
        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                s = json.load(f)["summary"]
            accs.append(s["pass_at_1"])
            fmts.append(s["format_rate"])
            lens.append(s["avg_token_length"])
            truncs.append(s.get("truncation_rate", 0.0))  # 确保这一行在循环内

        results.append({
            "prefix": prefix,
            "label": label,
            "n_seeds": len(files),
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "fmt_mean": float(np.mean(fmts)),
            "fmt_std": float(np.std(fmts)), \
            "trunc_mean": float(np.mean(truncs)),
            "trunc_std": float(np.std(truncs)),
            "len_mean": float(np.mean(lens)),
            "len_std": float(np.std(lens)),
        })
    return results


def plot_accuracy_and_format(results):
    labels = [r["label"] for r in results]
    acc_m = [r["acc_mean"] for r in results]
    acc_s = [r["acc_std"] for r in results]
    fmt_m = [r["fmt_mean"] for r in results]
    fmt_s = [r["fmt_std"] for r in results]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    rects1 = ax.bar(
        x - width / 2, acc_m, width, yerr=acc_s, capsize=3,
        label="Pass@1 Accuracy (%)", color="#2b5c8f", edgecolor="black", linewidth=0.6
    )
    rects2 = ax.bar(
        x + width / 2, fmt_m, width, yerr=fmt_s, capsize=3,
        label="Format Compliance (%)", color="#7ea8be", edgecolor="black", linewidth=0.6
    )

    ax.set_ylabel("Percentage (%)")
    ax.set_title("GSM8K Reasoning Performance & Format Compliance (Mean ± Std)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, loc="upper left")

    for rects, stds in ((rects1, acc_s), (rects2, fmt_s)):
        for r, s in zip(rects, stds):
            h = r.get_height()
            ax.annotate(
                f"{h:.1f}", xy=(r.get_x() + r.get_width() / 2, h + s),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5
            )

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_accuracy_format.pdf"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_accuracy_format.png"))
    plt.close()


def plot_efficiency_tradeoff(results):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    colors = ["#7f7f7f", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
    markers = ["o", "s", "^", "D", "*", "P"]
    sizes = [70, 70, 80, 80, 180, 110]

    for i, r in enumerate(results):
        ax.errorbar(
            r["len_mean"], r["acc_mean"],
            xerr=r["len_std"], yerr=r["acc_std"],
            fmt="none", ecolor=colors[i % len(colors)], alpha=0.5, capsize=2, zorder=2
        )
        ax.scatter(
            r["len_mean"], r["acc_mean"],
            c=colors[i % len(colors)], marker=markers[i % len(markers)],
            s=sizes[i % len(sizes)], edgecolors="black", linewidth=0.6, zorder=3
        )
        clean_label = r["label"].replace("\n", " ")
        ax.annotate(clean_label, (r["len_mean"], r["acc_mean"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=8)

    ax.set_xlabel("Average Generated Length (Tokens)  ← More Efficient")
    ax.set_ylabel("Pass@1 Accuracy (%)  → Better")
    ax.set_title("Accuracy vs. Token Efficiency Trade-off")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_efficiency_tradeoff.pdf"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_efficiency_tradeoff.png"))
    plt.close()


def print_latex_table(results):
    """直接打印可粘贴到 IEEE Overleaf 论文的主结果 LaTeX 表格"""
    print("\n=== LaTeX Table Snippet (Copy to Overleaf) ===")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Comparison of Alignment Methods on GSM8K Test Set (Mean $\pm$ Std).}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\hline")
    print(r"\textbf{Method} & \textbf{Pass@1 (\%)} & \textbf{Format (\%)} & \textbf{Trunc. (\%)} & \textbf{Avg. Tokens} \\")
    print(r"\hline")
    for r in results:
        name = r["label"].replace("\n", " ")
        acc_str = f"{r['acc_mean']:.1f} $\\pm$ {r['acc_std']:.1f}" if r["n_seeds"] > 1 else f"{r['acc_mean']:.1f}"
        fmt_str = f"{r['fmt_mean']:.1f} $\\pm$ {r['fmt_std']:.1f}" if r["n_seeds"] > 1 else f"{r['fmt_mean']:.1f}"
        trc_str = f"{r['trunc_mean']:.1f} $\\pm$ {r['trunc_std']:.1f}" if r["n_seeds"] > 1 else f"{r['trunc_mean']:.1f}"
        len_str = f"{r['len_mean']:.1f} $\\pm$ {r['len_std']:.1f}" if r["n_seeds"] > 1 else f"{r['len_mean']:.1f}"
        print(f"{name} & {acc_str} & {fmt_str} & {trc_str} & {len_str} \\\\")

    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    results = load_aggregated_metrics()
    if results:
        plot_accuracy_and_format(results)
        plot_efficiency_tradeoff(results)
        print_latex_table(results)
        print(f"\n[Plot] Saved IEEE figures to {FIGURES_DIR}/")
    else:
        print(f"[Plot] No metric JSON files found in {METRICS_DIR}/. Run evaluate.py first.")