"""Plot the deployment learning curves and measured adaptation costs of the independent cohort."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    root = Path(__file__).resolve().parent
    study = json.loads((root / "results/go20_summary.json").read_text())["followup"]
    font_file = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_file.exists():
        font_manager.fontManager.addfont(font_file)
        family = font_manager.FontProperties(fname=font_file).get_name()
    else:
        family = "sans-serif"
    plt.rcParams.update({"font.family": family, "svg.fonttype": "path", "svg.hashsalt": "go20"})
    names = {"angle_economy": "按环选角并增环", "angle_table": "仅四角单环", "reuse_first": "先复用再试环"}
    palette = {"angle_economy": "#9D4E38", "angle_table": "#526D87", "reuse_first": "#116048"}
    fig, (ax, cost) = plt.subplots(
        1, 2, figsize=(9.8, 3.65), gridspec_kw={"width_ratios": [1.25, 1]}, layout="constrained"
    )
    for arm, label in names.items():
        rows = study["per_seed"][arm]
        line = [100 * sum(r["D_first_curve"][k] for r in rows) / len(rows) for k in range(5)]
        style = {
            "angle_economy": ("-", "s", 5),
            "angle_table": ("--", "o", 8),
            "reuse_first": (":", "x", 5),
        }[arm]
        ax.plot(
            range(0, 65, 16),
            line,
            label=label,
            color=palette[arm],
            linestyle=style[0],
            marker=style[1],
            markersize=style[2],
            markerfacecolor="none",
            linewidth=2,
        )
    ax.set(
        title="首次遇到新规则 D",
        xlabel="该阶段已收到的教学反馈（条）",
        ylabel="封存棋面四题全对率（%）",
        ylim=(-4, 105),
        xticks=[0, 16, 32, 48, 64],
        yticks=[0, 25, 50, 75, 100],
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    keys = list(names)
    values = [study["arms"][k]["resources"]["affine_macs"] / 1e6 for k in keys]
    bars = cost.barh([names[k] for k in keys], values, color=[palette[k] for k in keys], height=0.48)
    cost.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
    cost.set(
        title="八个阶段的实际适应成本",
        xlabel="每个种子的仿射前向乘加（百万次）",
        xlim=(0, max(values) * 1.18),
    )
    cost.invert_yaxis()
    for panel in (ax, cost):
        panel.spines[["top", "right"]].set_visible(False)
        panel.title.set_fontsize(13)
    fig.savefig(root / "figures/go20_online.svg", metadata={"Date": None}, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
