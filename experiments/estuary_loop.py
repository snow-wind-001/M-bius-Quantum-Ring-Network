"""E21. Frozen language interventions and purchased action feedback. Offline tests never teach."""

from __future__ import annotations

import json
from multiprocessing import Pool
from time import perf_counter

import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.delta_loop import SEEDS, ROOT, balanced, digest
from experiments.delta_loop_budget import settle, OUT as SOURCE
from experiments.estuary_loop_text import OUT as TEXT, PLAN
from experiments.jetty_stream import prepare, panels
from mqr.studies.estuary_loop import Context, Learner, ARMS

OUT = ROOT / 'analysis/results/estuary_loop.json'
TRAIN = ('live', 'direct', 'hidden', 'even')


def layouts(seed: int) -> dict:
    """128 rows per panel, changing only nuisance wording or title-dependent counts."""
    x, k, t, y, slot = panels(seed, 64)
    rng = np.random.default_rng([seed, 210002])

    def change(m, offset):
        h = m.copy()
        h[:, :, 1] += offset
        return h, k, t, y, slot

    names = 4 + 2 * rng.integers(6, size=(8, 64))[slot]
    mixed = change(x, names)
    tied = x.copy()
    for j in range(8):
        rows = np.flatnonzero(slot == j)
        for person in (0, 1):
            pos = np.flatnonzero(x[rows[0], :, 0] == person)
            a = x[rows][:, pos, :]
            vote = a[:, :, 2][a[:, :, 1] == 0]
            order = rng.permutation(pos)
            pattern = np.r_[rng.permutation([0] * 9 + [1] * 7), rng.permutation([0] * 7 + [1] * 9)]
            tied[rows[:, None], order, 2] = vote[:, None] ^ pattern
            tied[rows[:, None], order, 1] = np.repeat([0, 1], 16)
    return dict(
        old=(x, k, t, y, slot),
        legacy=change(x, 2),
        mixed=mixed,
        tied=change(tied, 4 + 2 * rng.integers(6, size=(8, 64))[slot]),
        **{f'pair{i}': change(x, 4 + 2 * i) for i in range(6)},
    )


def exam(
    c: Context,
    layout: tuple,
    test: np.ndarray,
    w: np.ndarray,
    labels: range,
    state: np.ndarray | None = None,
) -> dict:
    """Original held-out actions and same positions under opposite decisions."""
    x, k, t, y, slot = layout
    if state is None:
        state = c.encode(x, k)
    i = np.array(labels)[:, None]
    votes = c.options(state[None], 2 * i + t)
    pick = ((votes @ w).round(12) > 0.5).astype(int)
    goal = (i % 2) ^ y
    ok = pick == goal
    hits = test[slot, 0, pick] == test[slot, 1, goal]
    return dict(
        route=ok.mean(),
        pair=(ok[::2] & ok[1::2]).mean(),
        hit=hits.mean(),
        actions=np.packbits(pick).tobytes().hex(),
        per_template=ok.mean(1).tolist(),
    )


def train(c: Context, stream: list, layout: tuple, test: np.ndarray, reference: list, idx: int) -> dict:
    p = Learner()
    records, old = [], []
    held = c.encode(*layout[:2])
    t0 = perf_counter()
    for i, ((m, k, q, _, trial),) in enumerate(stream):
        v = c.options(c.encode(m[None], np.array([k])), np.array([q]))[0]
        pick, buy = p.offer(v)
        evidence, bit, correct = settle(trial, pick, buy)
        p.settle(evidence if buy else None)
        if buy and evidence != reference[i]['evidence'][idx]:
            raise ValueError('Mismatch in restored checker')
        records.append([pick, bool(buy), evidence, bit, correct, p.weights().tolist()])
        if (i + 1) % 16 == 0:
            old.append(
                [
                    exam(c, layout, test, p.weights(), range(2 * j, 2 * j + 2), held)['route']
                    for j in range(i // 16 + 1)
                ]
            )
    decline = max(old[j][j] - stage[j] for j in range(3) for stage in old[j:])
    return dict(
        records=records,
        weight=p.weights().tolist(),
        paid=p.paid,
        old=old,
        drop=decline,
        stages=np.array([v[1] for v in records]).reshape(4, 16).sum(1).tolist(),
        online=np.mean([v[4] for v in records]) / 32,
        seconds=perf_counter() - t0,
    )


def run(seed: int) -> dict:
    previous = json.loads(SOURCE.read_text())
    data = json.loads(TEXT.read_text())
    if data['plan'] != digest(PLAN.read_bytes()):
        raise ValueError('Probe set changed')
    idx = SEEDS.index(seed)
    prep = perf_counter()
    trials, test, manifest = prepare(seed)
    stream, roles = balanced([(x,) for x in trials], (seed,))
    if (
        json.loads(json.dumps(manifest)) != previous['meta']['streams'][idx]
        or roles[0].tolist() != previous['meta']['roles'][idx]
    ):
        raise ValueError('History or role scheduling changed')
    decks = layouts(seed)
    prep = perf_counter() - prep
    students = {
        a: train(Context(data, a), stream, decks['old'], test, previous['runs']['full']['rows'], idx)
        for a in TRAIN
    }
    trials = {}
    t = perf_counter()
    for a in (*ARMS, 'cut', 'prior'):
        c = Context(data, {'cut': 'direct', 'prior': 'live'}.get(a, a))
        w = np.array(students[a if a in TRAIN else 'live']['weight'])
        if a == 'prior':
            w = np.full(4, 0.25)
        out = trials[a] = {}
        for d, layout in decks.items():
            if d.startswith('pair') and a not in ('live', 'hidden', 'direct'):
                continue
            state = c.encode(*layout[:2])
            out[d] = exam(c, layout, test, w, range(8, 20) if d == 'legacy' else range(20, 32), state)
            if d in ('old', 'mixed'):
                out['familiar' if d == 'old' else 'title'] = exam(c, layout, test, w, range(8), state)
    return dict(seed=seed, train=students, exam=trials, preparation=prep, evaluation=perf_counter() - t)


def summarize(rows: list) -> dict:
    means, delta = {}, {}
    for arm, panels_ in rows[0]['exam'].items():
        means[arm], delta[arm] = {}, {}
        for key in panels_:
            value = np.array([[r['exam'][arm][key][k] for k in ('route', 'pair', 'hit')] for r in rows])
            means[arm][key] = value.mean(0).tolist()
            delta[arm][key] = paired(
                [r['exam']['live'][key]['hit'] - r['exam'][arm][key]['hit'] for r in rows]
            )
    return dict(
        scores=means,
        live_minus=delta,
        direct_minus_hidden=paired(
            [r['exam']['direct']['mixed']['hit'] - r['exam']['hidden']['mixed']['hit'] for r in rows]
        ),
    )


def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    with Pool(3) as pool:
        rows = list(pool.map(run, SEEDS, chunksize=1))
    d = dict(
        plan=digest(PLAN.read_bytes()),
        text=digest(TEXT.read_bytes()),
        old=digest(SOURCE.read_bytes()),
        rows=rows,
        summary=summarize(rows),
        seconds=perf_counter() - start,
    )
    OUT.write_text(json.dumps(d, allow_nan=False) + '\n')
    print(d['seconds'], d['summary']['direct_minus_hidden'])
    for a, m in d['summary']['scores'].items():
        print(a, m['mixed'], m['tied'])


if __name__ == '__main__':
    main()
