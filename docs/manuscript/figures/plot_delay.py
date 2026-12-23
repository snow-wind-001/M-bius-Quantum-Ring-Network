"""Render delay.pdf and its source data from the local analysis/results directory."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEST = Path(__file__).resolve().parent
DATA = Path("analysis/results")
INK, MID, GRID = "#1B2935", "#536270", "#CDD5DA"
BLUE, RUST, VIOLET, TEAL = "#006999", "#B04700", "#695098", "#007864"
DELAYS = [0, 16, 64, 127]
WIDTH, HEIGHT = 170, 67  # mm


def records() -> list[dict]:
    """Export raw plotted values, retaining each contributing seed before averaging."""
    geometry = json.loads((DATA / "go22_geometry.json").read_text())
    visits = json.loads((DATA / "go22_visits.json").read_text())
    assert visits["delays"] == DELAYS and len(visits["seeds"]) == 16
    rows = []
    for item in geometry["rows"]:
        if item["kind"] != "fourier":
            continue
        spans = [item["teaching"], item["sealed"]]
        assert sum(x["count"] for x in spans) == geometry["schedules"] == 924
        value = min(x["min_singular"] for x in spans)
        rho, delay = item["rho"], item["delay"]
        assert math.isclose(value, rho ** (55 + delay), rel_tol=1e-12)
        rows.append(dict(panel="a", metric="min_singular", rho=rho, query="",
                         delay=delay, statistic="minimum", seed="", value=value))
    for panel, field, unit, factor in (("b", "accuracy", "accuracy_pct", 100),
                                      ("c", "signed_logit", "signed_logit", 1)):
        for task, name, count in (("single", "Singleton", 12), ("pair", "Product", 36)):
            group = visits["by_arm"]["decay"][task]
            seeds = group["by_seed"]
            assert sorted(map(int, seeds)) == visits["seeds"]
            assert all(r["fits"] == count for r in seeds.values())
            for i, delay in enumerate(DELAYS):
                base = dict(panel=panel, metric=unit, rho=0.97, query=name, delay=delay)
                values = [factor * seeds[str(s)][field][i] for s in visits["seeds"]]
                assert math.isclose(mean(values), factor * group[field][i], rel_tol=1e-12)
                for seed, value in zip(visits["seeds"], values):
                    rows.append(dict(**base, statistic="seed_mean", seed=seed, value=value))
                rows.append(dict(**base, statistic="mean", seed="", value=mean(values)))
    return rows


def plot(rows: list[dict]) -> None:
    """Draw trends at the measured delays only. Panels a and c use logarithmic axes."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.6, "text.color": INK, "axes.edgecolor": MID, "axes.linewidth": .55,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK,
        "ytick.color": INK, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    layout = (
        ("a", "Smallest singular value", 25, (-2.65, .22), [1, .1, .01]),
        ("b", "Probe accuracy (%)", 185, (72, 105), [75, 80, 85, 90, 95, 100]),
        ("c", "Mean signed margin", 353, (-4.15, .12), [1, .1, .01, .001, .0001]),
    )
    series = {
        "a": [(1., "Unit retention", BLUE, (84, .55)),
              (.97, "Attenuated", RUST, (83, .055))],
        "b": [("Singleton", "Singleton", VIOLET, (93, 102.6)),
              ("Product", "Product", TEAL, (94, 88))],
        "c": [("Singleton", "Singleton", VIOLET, (90, .068)),
              ("Product", "Product", TEAL, (52, .0017))],
    }
    for pane, title, left, limits, ticks in layout:
        fw, fh = fig.get_size_inches() * 72
        ax = fig.add_axes([left / fw, 32 / fh, 121 / fw, 131 / fh])
        fig.text((left + 56) / fw, 178 / fh, f"({pane})  {title}", size=9.4,
                 weight="bold", va="center", ha="center")
        transform = float if pane == "b" else math.log10
        ax.set(xlim=(-7, 134), xticks=DELAYS, ylim=limits, yticks=[transform(t) for t in ticks])
        ax.set_yticklabels([str(t) for t in ticks])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.45)
        for order, (key, name, color, xy) in enumerate(series[pane]):
            values = [r for r in rows if r["panel"] == pane and
                      r["rho" if pane == "a" else "query"] == key]
            points = [r for r in values if r["seed"] != ""]
            if points:
                ax.scatter([r["delay"] for r in points], [transform(r["value"]) for r in points],
                           marker="s" if order else "o", color=color, s=6, lw=0, alpha=.36)
            curve = sorted((r["delay"], r["value"]) for r in values if r["seed"] == "")
            assert [p[0] for p in curve] == DELAYS
            ax.plot(DELAYS, [transform(p[1]) for p in curve], color=color, lw=1.35,
                    linestyle=(0, (3, 1.6)) if order else "-", marker="s" if order else "o",
                    ms=4.3, mec="white", mew=.5, zorder=3)
            ax.text(xy[0], transform(xy[1]), name, color=color, ha="center", va="center",
                    size=8.7, weight="bold", bbox=dict(fc="white", ec="none", pad=.3))
    fig.text(.5, .036, "Extra silent steps after six writes per region", color=INK,
             ha="center", va="center", size=9.1)
    fig.savefig(DEST / "delay.pdf", metadata={k: None for k in
                ("Author", "Creator", "Producer", "CreationDate", "ModDate")})
    plt.close(fig)


if __name__ == "__main__":
    data = records()
    with (DEST / "delay.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    plot(data)
