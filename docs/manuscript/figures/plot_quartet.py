"""Plot the first held-out hybrid D quartet from data seed 10401.

Run from the experiment root with PYTHONPATH=. and PyTorch and Matplotlib.
In quartet.csv, points use 10 * row + column, pass is 100 and plies start at 0.
The mask covers actions 0..100 and is written in action order.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from experiments.go22_functions import TARGETS, hybrid_rule, make_batch, observe, prepare, verify
from mqr.go import BLACK, GoBoard
from mqr.studies.go22_stream import EVENTS

DEST = Path(__file__).resolve().parent
SEED, KEY = 10401, 3
# Eight initial A/B batches, eight phases of four batches plus four panels,
# then the held-out A, B, C and D panels, in order.
DRAW = 2 * 8 + 8 * (4 + 4) + KEY + 1
WIDTH, HEIGHT = 170 * 72 / 25.4, 82 * 72 / 25.4
INK, MID, RULE = "#182636", "#485E70", "#B2C1CC"
BLUE, RUST = "#006999", "#B04700"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": None,
})


def sample() -> tuple:
    """Match the real sealed panel, then extract one quartet in generator order."""
    targets = TARGETS[KEY]
    study = prepare(SEED, hybrid=True)
    panel = study["sealed"][KEY]
    raw = make_batch(SEED * 1000 + DRAW, len(panel.view), sealed=True, targets=targets)
    view = observe(raw, panel.view.keys)
    assert torch.equal(view.signs, panel.view.signs) and torch.equal(view.ages, panel.view.ages)
    layouts = verify(raw, targets, sealed=True)["layouts"]
    assert layouts == study["layouts"][-len(layouts) - len(study["starts"]):-len(study["starts"])]
    rows = raw[:4].tolist()
    visits = []
    for t in EVENTS:
        side = "LR"[rows[0][t] % 10 // 5]
        visits.append(side + str(1 + sum(v[0] == side for v in visits)))
    left, right = (EVENTS[visits.index(key)] for key in ("L1", "R6"))
    records = []
    for i, row in enumerate(rows):
        board = GoBoard(10)
        for p in row:
            board.play(p)
        assert board.to_play == BLACK
        legal = board.legal_moves()
        signs = [2 * int(row[t] >= 50) - 1 for t in (left, right)]
        label = 2 * hybrid_rule(row, KEY) - 1
        assert label == signs[0] * signs[1] == panel.labels[i].item()
        mask = "".join(str(int(a in legal)) for a in range(board.action_size))
        records.append([SEED, DRAW, 0, i + 1, left, right, *signs, label, mask, *row])
    assert len({r[9] for r in records}) == 1 and board.pass_action in legal
    with (DEST / "quartet.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["hybrid_seed", "D_draw", "quartet_index", "history", "L1_ply",
                         "R6_ply", "L1", "R6", "D", "mask_after_56",
                         *(f"point_at_{t}" for t in range(len(rows[0])))])
        writer.writerows(records)
    return rows, visits, records, board.board, len(legal) - 1


def draw() -> None:
    """Show the common position, visit schedule, and paired placement orders."""
    rows, visits, records, board, count = sample()
    left, right = records[0][4:6]
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), xticks=[], yticks=[])
    for edge in ax.spines.values():
        edge.set_visible(False)

    def label(x, y, s, *, color=INK, size=9, bold=False, ha="center"):
        ax.text(x, y, s, color=color, size=size, ha=ha, va="center",
                weight="bold" if bold else "normal", zorder=5)

    def line(x1, y1, x2, y2, color=RULE, lw=.55, ls="-"):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=1)

    label(3, 9, "(a)  Shared position after 56 plies", size=10, bold=True, ha="left")
    origin, top, gap = 25, 42, 17.35
    for n in range(10):
        x, y = origin + n * gap, top + n * gap
        label(x, top - 15, n, size=8.5, color=MID)
        label(origin - 16, y, n, size=8.5, color=MID)
        line(x, top, x, top + 9 * gap, "#8092A2")
        line(origin, y, origin + 9 * gap, y, "#8092A2")
    middle = origin + 4.5 * gap
    line(middle, top - 8, middle, top + 9 * gap + 8, MID, .75, "--")
    line(origin - 8, top + 4.5 * gap, origin + 9 * gap + 8, top + 4.5 * gap, MID, .75, "--")
    marked = {rows[0][t + offset]: color for t, color in ((left, BLUE), (right, RUST))
              for offset in (0, 2)}
    for p, stone in enumerate(board):
        if not stone:
            continue
        x, y = origin + p % 10 * gap, top + p // 10 * gap
        if p in marked:
            assert stone == BLACK
            ax.scatter(x, y, s=230, color=marked[p], linewidth=0, zorder=3)
            label(x, y, "−" if p < 50 else "+", color="white", size=12, bold=True)
        else:
            ax.scatter(x, y, s=140, color=INK if stone == BLACK else "white",
                       edgecolor=INK, linewidth=.9, zorder=2)
    label(origin + 2 * gap, 219, "Left (L)", color=BLUE, bold=True)
    label(origin + 7 * gap, 219, "Right (R)", color=RUST, bold=True)

    label(205, 9, "(b)  Public events in time order", size=10, bold=True, ha="left")
    for y, word in ((30, "Ply"), (47, "Visit")):
        label(205, y, word, size=8.5, bold=True, ha="left")
    for i, (t, visit) in enumerate(zip(EVENTS, visits)):
        x = 239 + i * 21
        tone = {"L1": BLUE, "R6": RUST}.get(visit, MID)
        for y, word in ((30, t), (47, visit)):
            label(x, y, word, color=tone, bold=tone != MID)
        if tone != MID:
            line(x - 7, 56, x + 7, 56, tone, 1.35)
    label(205, 70, "Each sign comes from the earlier of two black stones.", ha="left")
    label(205, 83, "Rows 0–4 give −1. Rows 5–9 give +1.", ha="left")

    label(205, 106, "(c)  Four histories for query D", size=10, bold=True, ha="left")
    label(478, 106, "Coordinates (row, column)", size=8.5, color=MID, ha="right")
    for x, s, color in ((218, "ID", INK), (271, f"L1  (plies {left}, {left+2})", BLUE),
                        (355, f"R6  (plies {right}, {right+2})", RUST), (440, "D = L1 × R6", INK)):
        label(x, 125, s, color=color, size=8.8, bold=True)
    line(205, 134, 478, 134, MID, .75)
    for x in (271, 355):
        line(x + 17, 137, x + 17, 199)
    for i, (row, values) in enumerate(zip(rows, records)):
        y = 144 + 16 * i
        label(218, y, i + 1)
        for t, x, color, sign in ((left, 271, BLUE, values[6]), (right, 355, RUST, values[7])):
            xy = [f"({p//10},{p%10})" for p in (row[t], row[t+2])]
            label(x - 10, y, " → ".join(xy), color=color)
            label(x + 27, y, "+1" if sign > 0 else "−1", color=color, bold=True)
        label(440, y, "+1" if values[8] > 0 else "−1", bold=True)
    line(205, 202, 478, 202, MID, .75)
    label(205, 219, f"In all four histories, Black can play the same {count} points or pass.", ha="left")
    fig.savefig(DEST / "quartet.pdf", metadata={
        "Author": None, "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)


if __name__ == "__main__":
    draw()
