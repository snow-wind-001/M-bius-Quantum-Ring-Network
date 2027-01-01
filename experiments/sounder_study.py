"""E26. Paid evidence over changing budgets, semantics and delayed returns."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.shoal_dialogue import ROOT, OUT, game, inputs, schedule, seven
from mqr.studies.sounder_agent import Selector

ARMS = ('learn', 'off', 'soft', 'equal', 'near', 'cold', 'late', 'queue', 'table', 'edit')
LIMITS = (16, 24, 32, 48)


def lock() -> dict:
    h = inputs()
    for p in [Path(__file__), ROOT/'analysis/sounder_plan.md',
              *(ROOT/f'mqr/studies/{s}.py' for s in ['sounder_agent', 'shoal_reserve', 'shoal_pilot'])]:
        h[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


def caps(seed: int, n: int, limit: int) -> list[int]:
    """Each consecutive quartet receives the four budgets once, or a fixed ceiling."""
    if n % 4 or limit not in (0, *LIMITS):
        raise ValueError('Bad budget schedule')
    if limit:
        return [limit] * n
    rng = random.Random(26000000 + seed)
    return [k for _ in range(n // 4) for k in rng.sample(LIMITS, 4)]


def run(args: tuple[int, str, int]) -> tuple:
    seed, arm, limit = args
    rows, panels = schedule(seed)
    s = Selector('learn' if arm in ('late', 'table', 'queue') else arm,
                 arm if arm in ('table', 'queue') else 'edit')
    limits = caps(seed, len(rows), limit)
    keys = seven()

    def cue(t):
        return np.stack([keys[w] for w in t.text])
    X = np.stack([cue(t.task) for t in rows])
    gold = np.array([c.task.lags for c in rows])
    tests = {k: (np.stack([cue(t) for t in ts]), np.array([t.lags for t in ts]))
             for k, ts in panels.items()}
    active, log, blind = {}, [], []
    digest = sha256()
    start = perf_counter()
    high = 0
    for i, c in enumerate(rows):
        if arm == 'late' and i < 8:
            continue
        if c.kind == 'change':
            active.pop(c.source, None)
        s.begin(X[i], limits[i])
        high = max(high, s.size() + s.reserve_bytes())
        decisions = [int(s.q == c.task.lags)]
        hits = 0
        margins = []
        for g in range(3):
            rec, h, flags = game(s, c.task, seed * 500 + i * 3 + g)
            digest.update(json.dumps(rec, separators=(',', ':')).encode())
            decisions.extend(map(int, flags))
            margins.append(rec['margin'])
            hits += h
        s.finish()
        assert s.settled and s.n <= s.cap and s.n == len(decisions) - 1
        entry = dict(i=i, kind=c.kind, stage=c.stage, cap=s.cap, fee=s.n,
                     curve=''.join(map(str, decisions)), hits=hits, margin=margins,
                     accepted=int(s.accepted), formal=int(s.q == c.task.lags),
                     lost=0, log_e=s.evidence, **s.record)
        active[i] = entry
        log.append(entry)
        ids = list(active)
        for v, q in zip(active.values(), (s.infer(X[ids]) == gold[ids]).all(1), strict=True):
            v['lost'] = max(v['lost'], v['formal'] - int(q))
        if i == len(rows) - 1 or rows[i+1].stage != c.stage:
            blind.append({k: ''.join(map(str, (s.infer(x) == y).all(1).astype(int)))
                          for k, (x, y) in tests.items()})
    return seed, arm + (str(limit) if limit else ''), dict(
        ledger=log, blind=blind, fees=s.meter['paid'], meter=dict(s.meter),
        seconds=perf_counter() - start, digest=digest.hexdigest(), credit=s.credit.tolist(),
        formal=sum(c.size() for c in s.channels), auxiliary=sum(h.size() for h in s.hints),
        reserved=s.reserve_bytes(), peak_reserve=s.peak, peak_open=high,
        path=sum(c.path for c in s.channels), drift=max(c.drift for c in s.channels))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--workers', type=int, default=5)
    opt = parser.parse_args()
    h = lock()
    seven()
    start = 26201 if opt.stress else 26101
    arms = ARMS[:4] if opt.stress else ARMS
    grid = (16, 48) if opt.stress else (0,)
    rows = {seed: {} for seed in range(start, start + 32)}
    todo = [(s, a, k) for s in rows for k in grid for a in arms]
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for seed, name, data in pool.map(run, todo):
            rows[seed][name] = data
            if len(rows[seed]) == len(arms) * len(grid):
                print(seed, flush=True)
    assert h == lock()
    dest = 'sounder_stress' if opt.stress else 'sounder_study'
    (OUT/f'{dest}.json').write_text(json.dumps(dict(inputs=h, rows=rows), allow_nan=False,
                                             separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
