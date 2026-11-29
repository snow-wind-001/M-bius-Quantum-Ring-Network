"""Plot the new-seed comparison of conditional and flat single-ring readouts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main() -> None:
    here = Path(__file__).resolve().parent
    data = json.loads((here / "results/go19_summary.json").read_text())["cohorts"]["readout"]["arms"]
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        (f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei") if f in fonts), "sans-serif"
    )
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "svg.hashsalt": "go19",
        }
    )
    fig, (curve, paired) = plt.subplots(1, 2, figsize=(9.3, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    colors = {"role_pair": "#865c3b", "conditional_group": "#517d59", "conditional_pair": "#175889"}
    names = {
        "role_pair": "平坦读出 · 配对目标",
        "conditional_group": "条件读出 · 仅分类",
        "conditional_pair": "条件读出 · 配对目标",
    }
    x = [0, 128, 256, 384, 512, 640]
    for arm, color in colors.items():
        ys = [v["all_four"] for v in data[arm]["curves"]["sealed"]]
        curve.plot(x, [v["mean"] * 100 for v in ys], marker="o", ms=3.5, color=color, label=names[arm])
        curve.fill_between(
            x, [100 * v["ci"][0] for v in ys], [100 * v["ci"][1] for v in ys], color=color, alpha=0.075
        )
    curve.set(
        title="同一批新种子的封存映射学习曲线",
        xlabel="旧经验之后的教学反馈数",
        ylabel="同棋面四题全对率（%）",
        xlim=(-8, 648),
        ylim=(0, 102),
        xticks=x,
        yticks=range(0, 101, 20),
    )
    curve.legend(fontsize=8, frameon=False, loc="best")
    paired.fill_between([80, 100], 80, 100, color="#cce1d0", alpha=0.6, zorder=0)
    paired.axhline(80, ls="--", lw=0.8, color="#65736d")
    paired.axvline(80, ls="--", lw=0.8, color="#65736d")
    for arm in ("role_pair", "conditional_pair"):
        ys = data[arm]["curves"]["sealed"][-1]
        paired.scatter(
            [100 * v for v in ys["invariant"]["seeds"]],
            [100 * v for v in ys["flip"]["seeds"]],
            marker="o" if arm == "conditional_pair" else "x",
            color=colors[arm],
            s=35,
            label=names[arm],
            alpha=0.85,
        )
    paired.set(
        xlabel="无关区改变且双题选对（%）",
        ylabel="相关区改变且双题选对（%）",
        title="每个学生的两项干预成绩",
        xlim=(-1, 102),
        ylim=(-1, 102),
        xticks=range(0, 101, 20),
        yticks=range(0, 101, 20),
    )
    paired.legend(fontsize=8, frameon=False, loc="lower right")
    for ax in (curve, paired):
        ax.grid(axis="y", color="#dbe2df", lw=0.6)
        ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.30, left=0.075, right=0.99, bottom=0.15, top=0.90)
    target = here / "figures/go19_roles.svg"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
