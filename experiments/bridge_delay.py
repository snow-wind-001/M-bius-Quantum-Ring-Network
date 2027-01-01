"""Post hoc delay audit. Never tune or train on the extended terminal games."""
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.bridge_online import CACHE, ROOT, curriculum
from mqr.go import GoBoard
from mqr.studies.bridge_board import CANDIDATES, Drill, labels
from mqr.studies.bridge_student import Language, Student

LAGS = (4, 16, 32)
MODES = ("full", "oracle_gate", "suffix", "clear")
TASKS = ("A", "B", "first", "second")


def branches(board: GoBoard) -> tuple:
    """Return both resulting positions, rejecting illegal and capturing continuations."""
    keys = []
    for point in CANDIDATES:
        fork = board.copy()
        if fork.play(point).captures:
            raise ValueError("Candidate would capture")
        keys.append(fork.position_key())
    return tuple(keys)


def start(row: np.ndarray) -> GoBoard:
    b = GoBoard(10)
    for move in row:
        result = b.play(int(move))
        assert not result.captures
    return b


def distractors(panel: np.ndarray, seed: int) -> np.ndarray:
    """Draw one legal suffix per layout without reading queries, answers or predictions."""
    rng = np.random.default_rng([seed, 940])
    suffix = np.empty((len(panel), max(LAGS)), int)
    _, group = np.unique(np.sort(panel, axis=1), axis=0, return_inverse=True)
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        assert len(rows) == 4
        boards = [start(row) for row in panel[rows]]
        for step in range(1, max(LAGS)+1):
            for x in rng.permutation(100).tolist():
                candidate = boards[0].copy()
                if min(abs(x//10-p//10)+abs(x%10-p%10) for p in CANDIDATES) <= 2:
                    continue
                if x in CANDIDATES or not candidate.is_legal(x) or candidate.play(x).captures:
                    continue
                try:
                    if step % 2 == 0:
                        branches(candidate)
                except ValueError:
                    continue
                break
            else:
                raise RuntimeError("No eligible suffix continuation")
            suffix[rows, step-1] = x
            for b in boards:
                result = b.play(x)
                assert not result.captures
            if step in LAGS:
                checks = {(b.position_key(), tuple(b.legal_moves()), branches(b)) for b in boards}
                assert len(checks) == 1
    return suffix


def extend(student: Student, panel: np.ndarray, suffix: np.ndarray, mode: str) -> np.ndarray:
    """Continue J [u,v] -> [-v,u] on all moves. Stored readout order is [v,u]."""
    if mode not in MODES or student.signs != [-1]:
        raise ValueError("Expected a signed student and a declared intervention")
    initial = student.state(panel)
    v, u = initial.transpose(1, 0, 2)
    if mode in ("suffix", "clear"):
        u, v = np.zeros_like(u), np.zeros_like(v)
    for t, points in enumerate(suffix.T):
        write = student.lm.event[t % 2, points] if mode in ("full", "suffix") else 0.
        u, v = -v+write, u
    return np.stack((v, u), axis=1)


def train(lm: Language, seed: int, axis: int, drill: Drill, batches: list) -> Student:
    """Reproduce the related arm, with 128+128+64+64 causal binary rewards."""
    student = Student(lm)
    for phase, q in curriculum(seed, axis, "related"):
        for moves in batches[phase]:
            state = student.state(moves)
            action, _ = student.predict(state, q)
            reward = drill.act(moves, action, q)
            y = np.where(reward, action, -action)
            student.feedback(state, q, y)
        if phase < 3:
            student.retain(state, q, y, reuse=phase < 2)
    assert student.n == 384
    return student


def cluster(lm: Language, seed: int) -> list:
    """Keep axes and all counterfactuals paired within the same layout seed."""
    drill = Drill(seed)
    for _ in range(8):
        drill.draw()
    panel = np.vstack([drill.draw() for _ in range(8)])
    batches = [[drill.draw() for _ in range(n)] for n in (8, 8, 4, 4)]
    suffix = distractors(panel, seed)
    rows = []
    for axis in range(2):
        student = train(lm, seed, axis, drill, batches)
        qs = [q for _, q in curriculum(seed, axis, "related")]
        truth = np.stack([labels(panel, q) for q in qs])
        clean = student.state(panel)

        def predict(state: np.ndarray) -> np.ndarray:
            return np.stack([student.predict(state, q)[0] for q in qs])

        reference = predict(clean)
        logs = {}
        for lag in LAGS:
            states = {m: extend(student, panel, suffix[:, :lag], m) for m in MODES}
            np.testing.assert_array_equal(states["oracle_gate"], clean)
            np.testing.assert_allclose(states["full"], clean+states["suffix"], atol=1e-13, rtol=0)
            logs[str(lag)] = {}
            for mode, h in states.items():
                answer = predict(h)
                correct = (answer == truth).sum(1)
                if mode in ("suffix", "clear"):
                    assert np.all(correct == len(panel)//2)
                logs[str(lag)][mode] = dict(correct=correct.tolist(),
                    changed=(answer != reference).sum(1).tolist())
        rows.append(dict(seed=seed, axis=axis, queries=qs, levels=logs,
                         clean=(reference == truth).sum(1).tolist(),
                         sha256=hashlib.sha256(np.c_[panel, suffix].astype("<i8").tobytes()).hexdigest()))
    return rows


def summarize(rows: list) -> dict:
    """Average two directions per seed, resample within the two target orders."""
    ids = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(9408)
    draws = np.hstack([rng.choice(np.flatnonzero(np.array(ids) % 2 == i),
                                  (10000, len(ids)//2)) for i in (0, 1)])
    clean = np.array([r["clean"] for r in rows])/128
    out = {"clean": clean.mean(0).tolist()}
    for lag in map(str, LAGS):
        out[lag] = {}
        for mode in MODES:
            scores = np.array([r["levels"][lag][mode]["correct"] for r in rows])/128
            diff = (scores-clean).reshape(len(ids), 2, 4).mean(1)
            out[lag][mode] = dict(accuracy=scores.mean(0).tolist(),
                first_by_axis=scores[:, 2].reshape(-1, 2).mean(0).tolist(),
                difference=diff.mean(0).tolist(),
                ci95=np.quantile(diff[draws].mean(1), [.025, .975], axis=0).tolist(),
                first_hits=int((scores[:, 2] >= .8).sum()))
    return out


def main() -> None:
    lm = Language.load(CACHE)
    rows = [r for s in range(5401, 5409) for r in cluster(lm, s)]
    summary = summarize(rows)
    result = dict(scope="exploratory terminal delay intervention", tasks=TASKS,
                  n_panel=128, seed_count=8, cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  summary=summary, rows=rows)
    (ROOT/"analysis/results/bridge_delay.json").write_text(json.dumps(result, indent=2)+"\n")
    print(summary["clean"])
    for lag in LAGS:
        print(lag, summary[str(lag)]["full"])


if __name__ == "__main__":
    main()
