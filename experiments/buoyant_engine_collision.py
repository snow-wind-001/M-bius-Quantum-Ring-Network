"""Post-hoc language ceiling, engine reporting ties, and matched history ablation."""

from __future__ import annotations

from copy import copy
from itertools import product
import json

import numpy as np

from experiments.buoyant_engine import DATA, OUT, SEEDS, TEXT, TEXTFILE, Student, digest, require
from experiments.buoyant_engine_score import Exam, answer

OUTPUT = DATA / 'buoyant_engine_collision.json'


def best_route(codes: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-board upper envelope of all binary lookups on the parsed objective alone."""
    actions = np.array(list(product((0, 1), repeat=4)))
    predictions = actions[:, codes]
    return (predictions[:, :, :, None] == y[None, :, None, :]).mean((1, 2)).max(0)


def cut(x: np.ndarray) -> np.ndarray:
    """Remove the four explicit history distances and renormalize, leaving the board intact."""
    z = x.copy()
    z[..., 12:] = 0.0
    return z / np.maximum(1.0e-12, np.linalg.norm(z, axis=-1, keepdims=True))


def review(row: dict, source: Exam, ablate: bool) -> tuple:
    exam = copy(source)
    if ablate:
        exam.x = cut(source.x)
    s = Student('unprotected')
    online, held = [], []
    events = [e for g in row['games']['active'] for e in g['events']]
    for j, e in enumerate(events[:48]):
        op, k = row['stream'][j]
        x = np.array(e['x'])
        choice = s.offer(e['code'], cut(x) if ablate else x, same=e['proposals'][0][1])
        ok = choice[0] == answer(op, e['pair'], e['verdict'])
        s.settle(ok if choice[1] else None)
        if not ablate:
            require(list(choice) == e['proposals'][2], 'decision drift')
        if j >= 24:
            online.append(ok)
            if j % 12 == 11:
                held.append(exam.test(s, op))
    require(s.fee == row['fees']['active'], 'fees')
    return np.mean(online), np.mean(held, 0)


def main() -> None:
    raw = json.loads(OUT.read_text())
    text = json.loads(TEXTFILE.read_text())
    codes = np.array([[text['scores'][phrase]['code'] for phrase in row] for row in TEXT])
    exam = Exam(raw, codes)
    tied = exam.ties[0]
    mask = ~(tied | exam.ties[2])
    d = exam.y[0] == exam.y[2]
    zero = sum(r['verdict']['probabilities'] == [0.0, 0.0] for r in raw['panels'].values())
    ceiling = best_route(codes[:, 2:], exam.y)
    require(np.all(ceiling == (7 - d.astype(int)) / 8), 'ceiling formula')
    train_ceiling = best_route(codes[:, :2], exam.y)
    require(np.all(train_ceiling == 7 / 8), 'teaching collision')
    games = {}
    for a in ('active', 'local', 'periodic', 'pooled'):
        matches = [r['games'][a] for r in raw['streams'].values()]
        games[a] = dict(
            terminal=sum(g['history'][-2:] == [100, 100] for ms in matches for g in ms),
            queries=4 * sum(len(ms) for ms in matches),
        )
    rng = np.random.default_rng(27627)

    def weights(n):
        return rng.multinomial(n, np.full(n, 1 / n), 5000) / n

    sw, bw = weights(len(SEEDS)), weights(len(exam.x))

    def estimate(x):
        m = sw @ x
        if m.ndim == 2:
            m = (m * bw).sum(1)
        return [float(x.mean()), *np.quantile(m, [0.025, 0.975]).tolist()]

    rows = [
        [review(raw['streams'][str(seed)], exam, cutoff) for seed in SEEDS]
        for cutoff in (False, True)
    ]
    stats = {}
    for j, key in enumerate(('late_actions', 'late_blind')):
        whole, less = [np.array([r[j] for r in rr]) for rr in rows]
        stats[key] = dict(
            with_history=estimate(whole), cut=estimate(less), difference=estimate(whole - less)
        )
    report = dict(
        archive=digest(OUT),
        policy_ties=int(tied.sum()),
        distance_ties=int(exam.ties[2].sum()),
        double_zero=zero,
        agree=int(d.sum()),
        total=len(d),
        ceiling=float(ceiling.mean()),
        train_ceiling=float(train_ceiling.mean()),
        clear_pairs=int(mask.sum()),
        clear_agree=int(d[mask].sum()),
        clear_ceiling=float(ceiling[mask].mean()),
        history=stats,
        games=games,
    )
    content = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if OUTPUT.exists():
        require(OUTPUT.read_text() == content, 'changed')
    else:
        OUTPUT.write_text(content)
    print(content)


if __name__ == '__main__':
    main()
