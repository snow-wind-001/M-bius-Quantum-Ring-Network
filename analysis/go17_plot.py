"""Plot first-exposure learning curves and paired seed uncertainty from the verified summary."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main() -> None:
    root = Path(__file__).resolve().parent
    data = json.loads((root / "results/go17_summary.json").read_text())["arms"]["growth"]["transfer"]
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    family = next((name for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei")
                   if name in installed), "sans-serif")
    plt.rcParams.update({"font.family": family, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "go17"})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.45), sharey=True)
    colors = {"first": "#156859", "fresh": "#244b86", "unrelated": "#9e5525"}
    labels = {"first": "先学相关规则", "fresh": "同容量从头学", "unrelated": "先学无关规则"}
    x = [0, 16, 32, 48, 64]
    for ax, task in zip(axes, "CD"):
        ax.axhline(80, color="#58616a", linewidth=.95, linestyle="--")
        for name, color in colors.items():
            curve = data[task][name]["curve"]
            ax.fill_between(x, [v["ci"][0]*100 for v in curve], [v["ci"][1]*100 for v in curve],
                            color=color, alpha=.10, linewidth=0)
            ax.plot(x, [p["mean"]*100 for p in curve], color=color, marker="o", markersize=3.7,
                    linewidth=2, label=labels[name])
        ax.set(title=f"初次学习 {task}", xlabel="新任务反馈数", xticks=x, ylim=(0, 101), xlim=(-2, 66))
        ax.grid(axis="y", color="#d9e3df", alpha=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("未保存棋面的正确率（%）")
    handles, text = axes[0].get_legend_handles_labels()
    fig.legend(handles, text, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.29, top=.87, left=.095, right=.99, wspace=.12)
    fig.savefig(root / "figures/go17_transfer.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
