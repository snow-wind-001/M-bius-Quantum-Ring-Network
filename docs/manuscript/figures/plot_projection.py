"""Reproduce the first protected adaptation in the opposite-action study.

Run from the experiment root with PYTHONPATH=. or from the extracted supplement.
The solver is observed without changing its inputs, outputs or update schedule.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.go22_functions import Student, old_data, prepare, transaction, update

DEST = Path(__file__).resolve().parent
RECORD = Path("analysis/results/go22_followup/opposite-current-10301.json")
INK, MID, GRID = "#1B2935", "#536270", "#CDD5DA"
BLUE, RUST, VIOLET = "#006999", "#B04700", "#695098"


def capture() -> dict:
    """Replay one archived transaction, collecting the exact 154-dimensional steps."""
    torch.set_num_threads(1)
    stream = prepare(10301, reverse=True, audit=False)
    student = Student("mixed", link_angle=math.pi / 4)
    for batch in stream["prior"]:
        update(student, batch.view, batch.labels, None)
    guard, past = old_data(student, stream["prior"])
    guard = replace(guard, weight_by_link=True)
    phase = stream["stream"][0]
    solver = update.__globals__["project_halfspaces"]
    calls = []

    def track(d, g, b, **kwargs):
        p, info = solver(d, g, b, **kwargs)
        calls.append((d.clone(), g.clone(), b.clone(), p.clone(), info))
        return p, info

    with patch.dict(update.__globals__, project_halfspaces=track):
        selected, receipt = transaction(student, phase["windows"][0], guard,
                                        past.select(slice(4)), phase["panels"], {})
    assert receipt == json.loads(RECORD.read_text())["train"]["receipts"][0]
    (d, g, b, p, info), = calls
    assert info["converged"] and g.shape == (16, 154)
    assert torch.equal(student.vector() + p, selected.vector())
    trial = student.copy()
    trial.install(student.vector() + d)

    # Orthonormal axes, with the positive vertical pointing from p to d.
    ey = (d - p) / (d - p).norm()
    tangent = d - (d @ ey) * ey
    ex = tangent / tangent.norm()
    basis = torch.stack([ex, ey], dim=1)
    torch.testing.assert_close(basis.T @ basis, torch.eye(2, dtype=d.dtype), atol=1e-12, rtol=0)
    for step in (d, p):
        torch.testing.assert_close(basis @ (basis.T @ step), step, atol=1e-12, rtol=0)
    # Tightness is tested on normalized rows, matching the solver's KKT scale.
    tight = (g @ p - b).abs() <= 1e-7 * g.norm(dim=1)
    assert tight.sum() == info["active"]
    return dict(record=RECORD.as_posix(), window=1, key="ABCD"[receipt["key"]],
                step_record=receipt["steps"]["reuse"]["step"], solver=info,
                before=student.vector().tolist(), raw=d.tolist(), projected=p.tolist(),
                normals=g.tolist(), bounds=b.tolist(), basis=basis.tolist(),
                normals_xy=(g @ basis).tolist(), tight=tight.tolist(),
                raw_xy=(d @ basis).tolist(), projected_xy=(p @ basis).tolist(),
                floors=guard.floor.tolist(), slack_before=guard.slack(student).tolist(),
                slack_raw=guard.slack(trial).tolist(), slack_projected=guard.slack(selected).tolist())


def polygon(data: dict, xlim: tuple, ylim: tuple) -> list[tuple]:
    """Clip the plot rectangle by all 16 restrictions G [ex ey] z >= b."""
    vertices = [(xlim[0], ylim[0]), (xlim[1], ylim[0]),
                (xlim[1], ylim[1]), (xlim[0], ylim[1])]
    for (a, b), c in zip(data["normals_xy"], data["bounds"]):
        result = []
        for (x, y), (u, v) in zip(vertices, vertices[1:] + vertices[:1]):
            s, t = a*x + b*y - c, a*u + b*v - c
            if s >= 0:
                result.append((x, y))
            if (s >= 0) != (t >= 0):
                r = s / (s - t)
                result.append((x + r*(u - x), y + r*(v - y)))
        vertices = result
    # The supporting line is horizontal here, up to the solver tolerance.
    assert abs(max(y for _, y in vertices) - data["projected_xy"][1]) < 1e-6
    return vertices


def plot(data: dict) -> None:
    """Show the linearized section at equal aspect and the nonlinear anchor checks."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MID,
        "axes.linewidth": .55, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(170 / 25.4, 77 / 25.4))
    fw, fh = fig.get_size_inches() * 72
    xlim, ylim = (-.06, .76), (-.18, .40)
    w = 201
    h = w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    a, b = [fig.add_axes([x / fw, 34 / fh, w / fw, h / fh]) for x in (35, 276)]
    for x, title in [(35, "(a)  Step projection"), (276, "(b)  Recomputed anchor slack")]:
        fig.text(x / fw, 208 / fh, title, size=9.6, weight="bold", ha="left", va="center")
    a.set(xlim=xlim, ylim=ylim, xticks=[0, .2, .4, .6], yticks=[-.1, 0, .1, .2, .3, .4])
    a.set_xlabel("Tangential component", labelpad=3)
    a.set_ylabel("Normal component", labelpad=1.4)
    vertices = polygon(data, xlim, ylim)
    a.fill(*zip(*vertices), color="#D8EDF4", lw=0, zorder=0)
    for (u, v), bound, tight in zip(data["normals_xy"], data["bounds"], data["tight"]):
        if tight:
            a.plot(xlim, [(bound - u*x)/v for x in xlim], color="#8797A3", lw=.65)
    for (r, s), (u, v) in zip(vertices, vertices[1:] + vertices[:1]):
        if (r == u and r in xlim) or (s == v and s in ylim):
            continue
        a.plot([r, u], [s, v], color=BLUE, lw=1.1)
    x, y = data["projected_xy"]
    dx, dy = data["raw_xy"]
    a.plot([], [], color="#8797A3", lw=.85, label="Tight constraint")
    a.plot([.19, .755], [y, y], ls=(0, (3, 1.5)), lw=1.1, color=VIOLET, label="Supporting line")
    a.plot([x + .02, x + .02, x], [y, y + .02, y + .02], lw=.7, color=VIOLET)
    a.plot([0, dx], [0, dy], lw=1.15, color=RUST, ls=(0, (3, 1.5)))
    a.plot([0, x], [0, y], lw=1.25, color=BLUE)
    a.annotate("", xy=(x, y), xytext=(dx, dy), arrowprops=dict(
        arrowstyle="-|>", color=INK, lw=1.25, shrinkA=2.7, shrinkB=2.2))
    a.scatter([0], [0], color=INK, s=12, zorder=5)
    a.text(-.015, -.048, "Zero")
    a.text(.07, -.09, "Feasible", color=BLUE, weight="bold")
    a.scatter([x], [y], marker="o", color=BLUE, s=27, ec="white", lw=.5, zorder=5)
    a.scatter([dx], [dy], marker="s", color=RUST, s=24, ec="white", lw=.5, zorder=5)
    a.text(dx + .02, dy + .01, "Raw", color=RUST, weight="bold")
    a.annotate("Projected", xy=(x, y), xytext=(.27, .012), color=BLUE, weight="bold",
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=.65, shrinkB=3))
    fig.legend(*a.get_legend_handles_labels(), ncol=2, loc="center", frameon=False,
               bbox_to_anchor=(135 / fw, 189 / fh), handlelength=1.9, columnspacing=1.1)
    b.set(xlim=(.25, 16.75), ylim=(-.247, .236), xticks=range(1, 17),
          yticks=[-.2, -.1, 0, .1, .2])
    b.set_xlabel("Saved anchor", labelpad=3)
    b.set_ylabel("Signed margin minus floor", labelpad=1.4)
    b.axvspan(.25, 16.75, ymax=.247 / (.247 + .236), color="#FCF2EB", lw=0)
    b.set_axisbelow(True)
    b.grid(axis="y", color=GRID, lw=.45)
    b.plot([.25, 16.75], [0, 0], lw=.9, color=INK)
    for i, (s, t) in enumerate(zip(data["slack_raw"], data["slack_projected"]), 1):
        b.plot([i - .16, i + .16], [s, t], color="#8999A4", lw=.95, zorder=2)
    for field, mark, name, tone in (("raw", "s", "Raw", RUST), ("projected", "o", "Projected", BLUE)):
        offset = -.16 if field == "raw" else .16
        b.scatter([i + offset for i in range(1, 17)], data["slack_" + field], marker=mark, label=name,
                  color=tone, s=23, ec="white", lw=.5, zorder=3)
    fig.legend(*b.get_legend_handles_labels(), ncol=2, loc="center", frameon=False,
               bbox_to_anchor=(376 / fw, 189 / fh), handlelength=1, columnspacing=1.7)
    fig.savefig(DEST / "projection.pdf", metadata={k: None for k in
                ("Author", "Creator", "Producer", "CreationDate", "ModDate")})
    plt.close(fig)


if __name__ == "__main__":
    trace = capture()
    plot(trace)
    (DEST / "projection.json").write_text(json.dumps(trace, indent=2) + "\n")
