"""Test stopping and liquidity without adding a single available black move."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.sounder_study import ROOT, OUT, game, lock, schedule, seven
from mqr.studies.sounder_fund import Review, Selector, allowance

ARMS = ('learn', 'review', 'off', 'hold') + tuple(
    p + str(n) for p in ('fixed', 'pool', 'roll') for n in (18, 20))


def inputs() -> dict:
    h = lock()
    for p in [Path(__file__), ROOT/'analysis/sounder_fund_plan.md', ROOT/'mqr/studies/sounder_fund.py']:
        h[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


def run(args: tuple[int, str]) -> tuple:
    seed, arm = args
    if arm not in ARMS:
        raise ValueError(arm)
    cls = Selector if arm in ('learn', 'off') else Review
    student = cls('off' if arm in ('off', 'hold') else 'learn')
    policy, rate = ('fixed', 48) if arm in ARMS[:4] else (arm[:-2], int(arm[-2:]))
    rows, tests = schedule(seed)
    keys = seven()

    def encode(t):
        return np.stack([keys[w] for w in t.text])
    X = np.stack([encode(c.task) for c in rows])
    gold = np.array([c.task.lags for c in rows])
    panels = {k: (np.stack([encode(t) for t in ts]), np.array([t.lags for t in ts]))
              for k, ts in tests.items()}
    active, ledger, blind = {}, [], []
    digest = sha256()
    start = perf_counter()
    for i, c in enumerate(rows):
        if c.kind == 'change':
            active.pop(c.source, None)
        cap = allowance(policy, rate, len(rows), i, student.meter['paid'])
        student.begin(X[i], cap)
        track = [int(student.q == c.task.lags)]
        margins = []
        hits = 0
        for g in range(3):
            rec, h, flags = game(student, c.task, seed * 500 + i * 3 + g)
            digest.update(json.dumps(rec, separators=(',', ':')).encode())
            track.extend(map(int, flags))
            margins.append(rec['margin'])
            hits += h
        student.finish()
        assert student.n <= cap and len(track) == student.n + 1
        e = dict(i=i, stage=c.stage, kind=c.kind, fee=student.n, cap=cap,
                 accepted=int(student.accepted), formal=int(student.q == c.task.lags),
                 review=int(getattr(student, 'reviewed', False)), lost=0,
                 curve=''.join(map(str, track)), hits=hits, margin=margins)
        active[i] = e
        ledger.append(e)
        ids = list(active)
        for old, q in zip(active.values(), (student.infer(X[ids]) == gold[ids]).all(1), strict=True):
            old['lost'] = max(old['lost'], old['formal'] - int(q))
        if i+1 == len(rows) or c.stage != rows[i+1].stage:
            blind.append({k: ''.join(map(str, (student.infer(x) == t).all(1).astype(int)))
                          for k, (x, t) in panels.items()})
    assert student.meter['paid'] <= len(rows) * rate
    return seed, arm, dict(ledger=ledger, fees=student.meter['paid'], blind=blind,
                           digest=digest.hexdigest(), seconds=perf_counter()-start,
                           meter=dict(student.meter), path=sum(c.path for c in student.channels),
                           drift=max(c.drift for c in student.channels))


def main() -> None:
    seven()
    h = inputs()
    data = {seed: {} for seed in range(26301, 26333)}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed, arm, row in pool.map(run, [(s, a) for s in data for a in ARMS]):
            data[seed][arm] = row
            if arm == ARMS[-1]:
                print(seed, flush=True)
    assert inputs() == h
    (OUT/'sounder_fund.json').write_text(json.dumps(dict(inputs=h, rows=data),
                                        separators=(',', ':'), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
