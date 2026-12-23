"""Render anonymous vector figures from the recorded Go22 studies.

Run from the repository root with Python 3 and Matplotlib. PDFs are written
next to this script. The data source is analysis/results relative to the cwd.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


DEST = Path(__file__).resolve().parent
DATA = Path("analysis/results")
INK, MID, GRID = "#1B2935", "#536270", "#CDD5DA"
BLUE, RUST, VIOLET = "#006999", "#B04700", "#695098"
HYBRID = {
    "expand": "Growth only",
    "sign": "Sign only",
    "combined": "Both",
    "shared": "Shared state",
    "isolated": "Uncoupled",
}
OPPOSITE = ("free", "veto", "initial", "output", "current", "adaptive")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 8.7,
    "axes.labelcolor": INK,
    "axes.edgecolor": MID,
    "axes.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.pad": 1.7,
    "ytick.major.pad": 1.7,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": None,
    "axes.unicode_minus": False,
})


def read(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def passing(item: dict) -> bool:
    return min(item["both_0"], item["both_1"]) >= 0.8


def metrics(record: dict) -> dict:
    windows = record["receipts"]
    stages = record["stages"]
    assert len(windows) == 32 and len(stages) == 33
    correct = 0
    for row in windows:
        before = row["pre"]["reuse"]
        assert len(before) == len(row["labels"]) == 16
        correct += sum(a == b for a, b in zip(before, row["labels"]))
    trajectory = [min(e[k]["accuracy"] for k in "AB") for e in stages]
    success = len(record["floors"]) == 16
    for k in "AB":
        success &= passing(stages[0][k])
        threshold = max(0.8, stages[0][k]["accuracy"] - 0.05)
        success &= all(e[k]["accuracy"] >= threshold for e in stages)
    order = record["order"]
    for k in "CD":
        i, j = 4 * order.index(k), 4 * order.rindex(k)
        success &= any(passing(e[k]) for e in stages[i:i+5])
        success &= passing(stages[j][k]) and passing(stages[-1][k])
    return {
        "prequential": correct / 512, "joint": success,
        "old_worst": min(trajectory), "curve": trajectory,
        "order": order, "seed": record["seed"],
    }


def records() -> tuple[dict, dict]:
    hybrid = read("go22_polarity.json")["hybrid"]["per_seed"]
    shared = read("go22_shared.json")["per_seed"]
    opposite = read("go22_followup.json")["opposite"]["per_seed"]
    assert shared["combined"] == hybrid["combined"]
    hybrid.update(shared)
    datasets = []
    for tag, scenario, methods, summary, first in (
        ("polarity", "hybrid", HYBRID, hybrid, 10401),
        ("followup", "opposite", OPPOSITE, opposite, 10301),
    ):
        data = {}
        for name in methods:
            check = {r["seed"]: r for r in summary[name]}
            rows = []
            for seed in range(first, first + 32, 2):
                train = read(f"go22_{tag}/{scenario}-{name}-{seed}.json")["train"]
                assert (train["seed"], train["study"], train["variant"]) == (seed, scenario, name)
                row = metrics(train)
                for field in ("prequential", "old_worst", "joint"):
                    assert row[field] == check[seed][field], (tag, name, seed, field)
                rows.append(row)
            data[name] = rows
        datasets.append(data)
    return tuple(datasets)


def axes(fig, x: float, y: float, width: float, height: float):
    fw, fh = fig.get_size_inches() * 72
    return fig.add_axes([x / fw, y / fh, width / fw, height / fh])


def label(fig, x: float, y: float, text: str, **kwargs):
    fw, fh = fig.get_size_inches() * 72
    fig.text(x / fw, y / fh, text, va="center", **kwargs)


def export(fig, name: str):
    fig.savefig(DEST / f"{name}.pdf", metadata={
        "Author": None, "Creator": None, "Producer": None,
        "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)


def evidence(hybrid: dict, opposite: dict) -> None:
    fig = plt.figure(figsize=(5.5, 2.2))
    label(fig, 3, 151, "(a)  Hybrid task", size=9.5, weight="bold")
    label(fig, 199, 151, "(b)  Opposite actions", size=9.5, weight="bold")
    a = axes(fig, 58, 28, 99, 102)
    a.set(xlim=(63, 100), ylim=(0, 5), yticks=[], xticks=[65, 75, 85, 95])
    a.spines["left"].set_visible(False)
    a.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    a.set_xlabel("Online accuracy (%)", labelpad=2.5)
    label(fig, 3, 136.5, "Variant", size=8.1, weight="bold")
    label(fig, 177, 136.5, "Joint", size=8.1, weight="bold", ha="center")
    for i, (key, name) in enumerate(HYBRID.items()):
        values = [100 * r["prequential"] for r in hybrid[key]]
        y = 4.5 - i
        joint = sum(r["joint"] for r in hybrid[key])
        tone = {"combined": BLUE, "expand": RUST, "sign": VIOLET}.get(key, INK)
        emphasis = "bold" if key == "combined" else "normal"
        if i == 3:
            fig.add_artist(Line2D([3/396, 192/396], [68.8/158.4]*2, lw=.5,
                                  transform=fig.transFigure, color=GRID))
        label(fig, 3, 28 + 20.4 * y, name, color=tone, weight=emphasis, size=8.45)
        label(fig, 177, 28 + 20.4 * y, f"{joint}/16", color=tone,
              ha="center", weight=emphasis, size=8.45)
        # Stagger only the vertical positions. Each horizontal coordinate is exact.
        # For the three degenerate rows the observations coincide with the mean.
        if max(values) > min(values):
            order = sorted(range(16), key=values.__getitem__)
            offsets = [-.23, .18, -.08, .31, -.32, .05, -.16, .25]
            a.scatter([values[j] for j in order], [y + offsets[n % 8] for n in order],
                      color=tone, alpha=.56, s=7.5, lw=0, zorder=2)
        a.scatter(mean(values), y, color=tone, edgecolor="white",
                  linewidth=.55, s=27, marker="D", zorder=4)
    b = axes(fig, 241, 28, 149, 110)
    b.set(xlim=(49, 91), ylim=(-5, 106), xticks=[50,60,70,80,90], yticks=[0,25,50,75,100])
    b.set_xlabel("Online accuracy (%)", labelpad=2.5)
    b.set_ylabel("Worst A/B accuracy (%)", labelpad=1.7)
    b.set_axisbelow(True)
    b.grid(color=GRID, lw=.45)
    specification = {
        "veto": ("Finite check only", (60, 90), MID, "s"),
        "initial": ("Initial", (56, 71), VIOLET, "^"),
        "current": ("Current", (82.5, 93), BLUE, "o"),
        "output": ("Readout", (81, 39), "#555555", "v"),
        "adaptive": ("Adaptive", (56, 33), MID, "P"),
        "free": ("Unprotected", (62, 12), RUST, "X"),
    }
    for k, (name, xy, color, shape) in specification.items():
        rows = opposite[k]
        x = [100 * r["prequential"] for r in rows]
        y = [100 * r["old_worst"] for r in rows]
        b.scatter(x, y, marker=shape, color=color, zorder=2, s=7, alpha=.58, linewidth=0)
        b.scatter(mean(x), mean(y), color=color, edgecolor="white",
                  linewidth=.6, s=28, marker="D", zorder=4)
        b.annotate(name, xy=(mean(x), mean(y)), xytext=xy, va="center", ha="center",
                   color=color, weight="bold" if k == "current" else "normal", size=8.2,
                   arrowprops=dict(arrowstyle="-", color=color, lw=.55, shrinkB=3.7, shrinkA=1.6),
                   bbox=dict(fc="white", ec="none", pad=.25), zorder=5)
    export(fig, "evidence")


def trajectories(hybrid: dict) -> None:
    fig = plt.figure(figsize=(5.5, 1.95))
    methods = (("expand", "Growth only", RUST, (0,(4,1.8)), "s"),
               ("sign", "Sign only", VIOLET, (0,(1.2,1.2)), "^"),
               ("combined", "Both", BLUE, "-", "o"))
    curves = defaultdict(list)
    for key, *_ in methods:
        for r in hybrid[key]:
            curves[r["order"], key].append(r["curve"])
    for pane, order in enumerate(("CDACBDBA", "DCBDACAB")):
        origin = (36, 221)[pane]
        a = axes(fig, origin, 32, 164, 79)
        a.set(xlim=(0,32), ylim=(50,104), xticks=range(0,33,8), yticks=[50,60,70,80,90,100])
        a.set_xticklabels([str(16*i) for i in range(0,33,8)])
        a.set_axisbelow(True)
        a.grid(axis="y", color=GRID, lw=.4)
        for phase, key in enumerate(order):
            if key in "CD":
                a.axvspan(phase*4, phase*4+4, color="#E8EEF2", zorder=-1, lw=0)
            a.text(phase*4+2, 108, key, ha="center", va="center", size=8.2, weight="bold")
            a.axvline(phase*4, color=GRID, lw=.5, zorder=0)
        if pane:
            a.tick_params(labelleft=False)
        else:
            a.set_ylabel("Worse of A, B (%)", labelpad=2)
        for key, name, tone, ls, mrk in methods:
            sample = curves[order, key]
            assert len(sample) == 8
            path = [100 * mean(t) for t in zip(*sample, strict=True)]
            a.plot(range(33), path, color=tone, linestyle=ls, lw=1.25, label=name,
                   marker=mrk, ms=3.0, markevery=4, mew=.3, mec="white", clip_on=False)
    fig.legend(*a.get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False,
               bbox_to_anchor=(.533, 1.012), fontsize=8.5, handlelength=2.3, columnspacing=2)
    label(fig, 210.5, 7, "Teaching labels since initial training", size=8.7, ha="center")
    export(fig, "trajectories")


def source_data(hybrid: dict, opposite: dict) -> None:
    """Export the plotted paired rates as percentages and all 33 checkpoint scores."""
    with (DEST / "evidence.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["study", "arm", "seed", "order", "online_pct",
                         "old_min_pct", "joint", *(f"old_pct_{t}" for t in range(33))])
        for study, arms in [("hybrid", hybrid), ("opposite", opposite)]:
            for arm, rows in arms.items():
                for row in rows:
                    writer.writerow([study, arm, row["seed"], row["order"],
                                     100 * row["prequential"], 100 * row["old_worst"],
                                     int(row["joint"]), *(100 * v for v in row["curve"])])


if __name__ == "__main__":
    source = records()
    source_data(*source)
    evidence(*source)
    trajectories(source[0])
