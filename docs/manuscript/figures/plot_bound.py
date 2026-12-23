"""Render general and affine single-score bounds and cohort III readout refits."""
from __future__ import annotations

import json
from statistics import mean

from plot_evidence import BLUE, DEST, GRID, INK, MID, RUST, VIOLET, axes, export, label, plt, read

RESULTS = DEST.parent / "artifact" / "results"


def frontier() -> tuple[list[float], list[float]]:
    """Check the 65 integer witnesses and return error and pair percentages."""
    data = json.loads((RESULTS / "staircase.json").read_text(encoding="utf-8"))
    assert data["word_count"] == 4096 and data["pairs_per_axis"] == 2048
    rows = data["frontier"]
    assert [r["k"] for r in rows] == list(range(65))
    x, y = [], []
    for k, row in enumerate(rows):
        assert row["a_errors"] == 16*k
        assert row["d_x6_pairs"] == row["d_y1_pairs"] == 1024 + 16*k
        x.append(100 * row["a_errors"] / data["word_count"])
        y.append(100 * row["d_x6_pairs"] / data["pairs_per_axis"])
    assert x[12] <= 5 < x[13] and y[12] == 59.375
    assert y[38] < 80 <= y[39] and 100 - x[39] == 84.765625
    return x, y


def records() -> dict[str, list[float]]:
    """Validate full-domain endpoints and average the worse old key within seed first."""
    summary = RESULTS / "cube_summary.json"
    check = json.loads(summary.read_text(encoding="utf-8"))["arms"]["3_hybrid_sign"]
    assert check["final_applicable"] == 16 and check["uniform_final_A"] == 1.0
    assert check["uniform_final_pairs"] == [0.0, 0.0]
    streams = [s for s in read("go23.json")["streams"] if 10401 <= s["seed"] <= 10431]
    assert sorted(s["seed"] for s in streams) == list(range(10401, 10432, 2))
    curves = {}
    for name in ("sign", "expand"):
        rows = [s["arms"][name] for s in streams]
        for row in rows:
            assert len(row["accuracy_path"]) == 33 and min(row["accuracy_path"]) == row["old"]
            assert row["refit_path"] == [[1.0, 1.0]] * 33
        curves[name] = [100 * mean(values) for values in zip(*(r["accuracy_path"] for r in rows))]
    curves["refit"] = [100.] * 33
    return curves


def render(curves: dict[str, list[float]]) -> None:
    """Show the population inequality separately from the held-out exam trajectories."""
    fig = plt.figure(figsize=(6.5, 3.1))
    label(fig, 1, 214, "(a)  General bound", size=9.5, weight="bold")
    label(fig, 166, 214, "(b)  Affine in x, enlarged", size=9.5, weight="bold")
    label(fig, 327, 214, "(c)  Held-out old tasks", size=9.5, weight="bold")
    left = axes(fig, 33, 31, 115, 168)
    left.set(xlim=(0, 30), ylim=(0, 100), xticks=(0, 5, 10, 15, 20, 25, 30), yticks=range(0, 101, 20),
             xlabel="A error (%)", ylabel="D pair accuracy (%)")
    left.grid(axis="y", color=GRID, linewidth=.45)
    left.set_axisbelow(True)
    left.fill_between([0, 25], [50, 100], 100, color="#E8EFF4", lw=0)
    left.plot([0, 25, 30], [50, 100, 100], color=BLUE, lw=1.6, clip_on=False)
    left.axhline(80, ls=(0, (3, 2)), lw=.9, color=MID)
    left.plot([5, 5], [0, 60], ls=":", lw=.8, color=MID)
    left.text(1.0, 90, "Excluded", color=MID)
    left.text(29.5, 75, "80% target", va="top", ha="right", color=MID)
    left.plot(5, 60, "o", color=BLUE, ms=4)
    left.text(6.5, 58, "5% error, 60% ceiling", va="top", color=BLUE)
    left.plot(0, 50, "o", color=INK, ms=4.8, clip_on=False)
    left.annotate("Attainable at 50%", (0, 50), (6.5, 34), va="center", color=INK,
                  arrowprops=dict(arrowstyle="-", color=INK, lw=.6))
    left.plot(0, 0, "D", color=VIOLET, ms=4.5, clip_on=False)
    left.annotate("Sign only, all 16 fits", (0, 0), (6.5, 11), va="center", color=VIOLET,
                  arrowprops=dict(arrowstyle="-", color=VIOLET, lw=.6))

    x, y = frontier()
    for bottom, center, k, text in (
            (128, 5, 12, "A ≥ 95%   →   D ≤ 59.375%"),
            (31, 15, 39, "D ≥ 80%   →   A ≤ 84.765625%")):
        zoom = axes(fig, 185, bottom, 117, 56)
        label(fig, 243.5, bottom+67, text, ha="center", size=8.6, weight="bold")
        xlim = center-1, center+1
        ylim = 50 + 2*xlim[0], 50 + 2*xlim[1]
        zoom.set(xlim=xlim, ylim=(ylim[0]-.85, ylim[1]), xticks=range(center-1, center+2),
                 yticks=range(ylim[0], ylim[1]+1, 2))
        zoom.grid(axis="y", color=GRID, linewidth=.45)
        zoom.set_axisbelow(True)
        zoom.plot(xlim, ylim, lw=1., ls=(0, (4, 2)), color=BLUE)
        zoom.step(x, y, where="post", color=RUST, lw=1.35)
        zoom.plot(x[k], y[k], marker="o", color=RUST, ms=4.)
        if k == 12:
            zoom.axvline(5, color=MID, lw=.8, ls=":")
        else:
            zoom.axhline(80, color=MID, lw=.8, ls=":")
            zoom.set_xlabel("A error budget (%)")

    right = axes(fig, 345, 31, 117, 128)
    right.set(xlim=(0, 32), ylim=(60, 101), xticks=range(0, 33, 8), yticks=range(60, 101, 10),
              xlabel="Adaptation window", ylabel="Lower A/B accuracy (%)")
    right.grid(axis="y", color=GRID, linewidth=.45)
    right.set_axisbelow(True)
    for key, name, color, marker in (("expand", "Growth only", RUST, "o"),
                                      ("sign", "Sign only", VIOLET, "D")):
        right.plot(range(33), curves[key], color=color, lw=1.15, marker=marker, ms=2.5,
                   markevery=2, label=name, clip_on=False)
    right.plot(range(33), curves["refit"], ls=(0, (4, 2)), lw=1.4, color=BLUE,
               label="Offline refit, both policies")
    right.legend(loc="lower left", bbox_to_anchor=(-.11, 1.04), frameon=False,
                 borderaxespad=.1, fontsize=8.2,
                 handletextpad=.5, handlelength=1.9, labelspacing=.45)
    export(fig, "bound")


if __name__ == "__main__":
    render(records())
