"""Plot prospective learning curves and the paired end-of-stream effect of a growth trial."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main() -> None:
    root = Path(__file__).resolve().parent
    data = json.loads((root / "results/go18_summary.json").read_text())
    arms = data["arms"]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next(
        (font for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei") if font in installed),
        "sans-serif",
    )
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "go18",
        }
    )
    fig, (curves, paired) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    policies = (
        ("guided_gate", "seen", "指导增环 · 已见组合", "#32693b"),
        ("guided_gate", "semantic", "指导增环 · 陌生语义", "#175d91"),
        ("random_one", "semantic", "均衡随机单环 · 陌生语义", "#975428"),
    )
    x = list(range(0, 513, 64))
    curves.axhline(80, color="#697279", linewidth=1, linestyle="--")
    for arm, field, name, color in policies:
        points = arms[arm]["curve"][field]
        curves.plot(
            x, [100 * p["mean"] for p in points], label=name, color=color, linewidth=2, marker="o", ms=3
        )
        curves.fill_between(
            x,
            [100 * p["ci"][0] for p in points],
            [100 * p["ci"][1] for p in points],
            color=color,
            alpha=0.08,
            linewidth=0,
        )
    curves.set(
        xlim=(-5, 517),
        ylim=(0, 102),
        xticks=x[::2],
        yticks=range(0, 101, 20),
        title="同一在线学生的学习过程",
        xlabel="已用于教学的反馈数",
        ylabel="正式留出正确率（%）",
    )
    curves.legend(frameon=False, fontsize=8, loc="lower right")
    gains = data["comparisons"]["guided_gate-guided_one"]["semantic"]["seeds"]
    publications = arms["guided_gate"]["promoted"]
    paired.axvline(0, color="#697279", linewidth=1, linestyle="--")
    for y, (gain, birth) in enumerate(zip(gains, publications)):
        color = "#175d91"
        xval = 100 * gain
        paired.hlines(y, min(0, xval), max(0, xval), color=color, linewidth=2)
        paired.plot(xval, y, "o", ms=6, markeredgecolor=color, markerfacecolor=color if birth else "white")
    paired.set(
        yticks=range(len(gains)),
        yticklabels=data["seeds"],
        xlim=(-5, 16),
        xticks=[-5, 0, 5, 10, 15],
        title="增环相对同教学单环的最终收益",
        xlabel="陌生语义正确率差（百分点）",
        ylabel="训练种子",
    )
    paired.invert_yaxis()
    for ax in (curves, paired):
        ax.grid(axis="y", color="#dce4df", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.15, top=0.90, wspace=0.34)
    target = root / "figures" / "go18_transfer.svg"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
