"""Post-hoc interventions on the same E17 JGDB streams. No new samples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.sail_go import (
    ARCHIVE, RESULT, SEED, STUDENTS, WINDOW, basis, draw_games, evaluate,
    gap_vector, predict, present_student, score, step_after_label,
)


MODES = {
    "full": (False, "pair"), "full_reset": (False, "reset"), "full_guard": (False, "guard"),
    "half": (True, "pair"), "half_guard": (True, "guard"), "half_plain": (True, "plain"),
    "half_reset": (True, "reset"),
}
OUTPUT = Path("analysis/results/sail_go_extra.json")


def guard(weight: np.ndarray, delta: np.ndarray, anchors: list) -> tuple[np.ndarray, int]:
    """Accept the largest allowed dyadic trial preserving every recorded winner."""
    for i in range(9):
        trial = weight + delta / (2**i)
        if all(predict(x, trial).argmax() == winner for x, winner in anchors):
            return trial, i
    return weight, 9


def buy(phase: int, index: int, half: bool) -> bool:
    """One-based count within a phase. Independent of labels or outcomes."""
    return not half or phase == 0 or index % 2 == 0


def simulate_extra(stream: list, half: bool, mode: str) -> dict:
    """Re-run reduced spend through C, preserving the actual B trajectory."""
    weight = np.zeros(stream[0][0][0][0].shape[1])
    rows = np.empty((0, len(weight)))
    # Saved winners for auditing; only guard may inspect these during updates.
    audit, memory, live, paths, paid, depth = [], [], [], [], 0, []
    old = [[], []]
    length = 0.
    for phase, (train, check) in enumerate(stream):
        if mode == "reset":
            weight.fill(0.)
        normals = basis(rows)
        purchased, path = [], []
        for i in range(len(train) + 1):
            if i % WINDOW == 0:
                path.append(evaluate(check, weight))
                for j in range(phase):
                    old[j].append(evaluate(stream[j][1], weight)[0])
            if i == len(train):
                break
            x, target = train[i]
            logits = predict(x, weight)
            if phase:
                live.append(score(logits, target)[0])  # evaluator only
            if not buy(phase, i + 1, half):
                continue
            paid += 1
            if len(purchased) < 4:
                purchased.append((x, target))
            delta = step_after_label(x, logits, target, normals, None)
            trial, backtracks = guard(weight, delta, memory)
            length += float(np.linalg.norm(weight - trial))
            depth.append(backtracks)
            weight = trial
        paths.append(np.array(path))
        if phase < 2:
            old[phase].append(path[-1][0])
            winners = [(x, int(predict(x, weight).argmax())) for x, _ in purchased]
            audit.extend(winners)
            if mode == "guard":
                memory.extend(winners)
            if mode in ("pair", "guard"):
                new = np.stack([gap_vector(x, weight, y) for x, y in purchased])
                rows = np.concatenate((rows, new))
    return {
        "paid": paid, "curves": np.array(paths).tolist(),
        "end": float(np.mean([p[-1][0] for p in paths[1:]])),
        "live": float(np.mean(live)), "length": length,
        "forget_a": float(old[0][0] - min(old[0])),
        "forget_b": float(old[1][0] - min(old[1])),
        "a_flips": sum(int(predict(x, weight).argmax() != w) for x, w in audit[:4]),
        "b_flips": sum(int(predict(x, weight).argmax() != w) for x, w in audit[4:]),
        "reduced": sum(0 < count < 9 for count in depth), "rejected": depth.count(9),
        "guard_bytes": sum(x.nbytes + 8 for x, _ in memory),
    }


def main() -> None:
    main_run = json.loads(RESULT.read_text())
    records = []
    games, counts = draw_games(ARCHIVE)
    if counts != main_run["draw"]:
        raise ValueError("draw mismatch")
    for student in range(STUDENTS):
        stream = [[[(p.encode(8), int(np.flatnonzero(p.legal == y)[0])) for p, y in rows]
                   for rows in phase] for phase in present_student(games, student)]
        trials = {name: simulate_extra(stream, *spec) for name, spec in MODES.items()}
        for name, original in [("full", "protected"), ("full_reset", "reset")]:
            reference = main_run["streams"][student][original]
            np.testing.assert_allclose(trials[name]["curves"], [p["curve"] for p in reference["phases"]],
                                       rtol=0., atol=1e-12)
            np.testing.assert_allclose(trials[name]["forget_a"], reference["forget_a"],
                                       rtol=0., atol=1e-12)
            if trials[name]["a_flips"] != reference["a_top_changes"]:
                raise AssertionError("replay drift")
        records.append(trials)
    summary, comparisons = {}, {}
    for name in MODES:
        summary[name] = {k: float(np.mean([r[name][k] for r in records]))
                         for k in records[0][name] if k != "curves"}
    indices = np.random.default_rng(SEED + 2).integers(STUDENTS, size=(10_000, STUDENTS))
    for left, right in [
        ("half", "full_reset"), ("half", "half_reset"), ("half", "half_plain"),
        ("half", "full"), ("full_guard", "full"), ("half_guard", "half"),
    ]:
        contrast = {}
        for metric in ["end", "live", "forget_a", "forget_b", "length"]:
            diff = np.array([r[left][metric] - r[right][metric] for r in records])
            contrast[metric] = [float(diff.mean()), *np.quantile(diff[indices].mean(1), [.025, .975]).tolist()]
        comparisons[f"{left}_minus_{right}"] = contrast
    out = {"scope": "post-hoc replay of same JGDB games", "summary_per_student": summary,
           "mean_lo_hi": comparisons, "streams": records}
    OUTPUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

