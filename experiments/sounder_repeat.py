"""Prospective follow-up: can we skip confirming only fully registered answers?"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from analysis.sounder_verify import summarize, comparison, paired
from experiments.sounder_fund import ROOT, OUT, inputs, run, game, schedule, seven
from mqr.studies.sounder_fund import Review, Selector


class RegisteredReview(Review):
    """Continue buying on any unregistered role, even if the current answer agrees."""

    def receipt(self, correct: bool | None) -> None:
        if self.context:
            super().receipt(correct)
        else:
            Selector.receipt(self, correct)


def candidate(seed: int) -> dict:
    keys = seven()
    tasks, panels = schedule(seed)
    def encode(t):
        return np.stack([keys[w] for w in t.text])
    X = np.stack([encode(c.task) for c in tasks])
    panel = {k: (np.stack([encode(t) for t in ts]), np.array([t.lags for t in ts]))
             for k, ts in panels.items()}
    y = np.array([c.task.lags for c in tasks])
    s = RegisteredReview()
    active, ledger, blind = {}, [], []
    digest = sha256()
    start = perf_counter()
    for i, c in enumerate(tasks):
        if c.kind == 'change':
            active.pop(c.source, None)
        s.begin(X[i])
        curve = [int(s.q == c.task.lags)]
        margins, hits = [], 0
        for g in range(3):
            rec, h, flags = game(s, c.task, seed*500+i*3+g)
            digest.update(json.dumps(rec, separators=(',', ':')).encode())
            hits += h
            margins.append(rec['margin'])
            curve.extend(map(int, flags))
        s.finish()
        assert s.n == len(curve)-1 and (not s.reviewed or (s.context and s.n >= 3 and not s.accepted))
        active[i] = dict(i=i, kind=c.kind, stage=c.stage, cap=48, fee=s.n, hits=hits,
                         curve=''.join(map(str, curve)), margin=margins, context=s.context,
                         review=int(s.reviewed), accepted=int(s.accepted), formal=int(s.q == c.task.lags), lost=0)
        ledger.append(active[i])
        ids = list(active)
        for r, ok in zip(active.values(), (s.infer(X[ids]) == y[ids]).all(1), strict=True):
            r['lost'] = max(r['lost'], r['formal'] - int(ok))
        if i+1 == len(tasks) or tasks[i+1].stage != c.stage:
            blind.append({k: ''.join(map(str, (s.infer(x) == label).all(1).astype(int)))
                          for k, (x, label) in panel.items()})
    return dict(ledger=ledger, blind=blind, meter=dict(s.meter), fees=s.meter['paid'],
                seconds=perf_counter()-start, digest=digest.hexdigest(), path=sum(c.path for c in s.channels),
                drift=max(c.drift for c in s.channels))


def evaluate(args: tuple) -> tuple:
    seed, arm = args
    return seed, arm, candidate(seed) if arm == 'known' else run(args)[-1]


def signature() -> dict:
    h = inputs()
    for p in (Path(__file__), ROOT/'analysis/sounder_repeat_plan.md', ROOT/'analysis/sounder_verify.py'):
        h[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


def analyze(data: dict) -> dict:
    assert data['inputs'] == signature()
    rows = list(data['rows'].values())
    stats = {k: [summarize(v[k]) for v in rows] for k in ('learn', 'review', 'known')}
    effect = {}
    for k in ('learn', 'review'):
        e = comparison(stats['known'], stats[k], 'review')
        e['joint_blind'] = bool(e['success'] and min(e['delta'][v][1] for v in ('new_A', 'B')) >= -.02)
        effect[k] = e
    return dict(stats={k: {j: paired([a[j] for a in x]) for j in x[0]} for k, x in stats.items()},
                effect=effect, games=sum(len(v[a]['ledger'])*3 for v in rows for a in v))


def main() -> None:
    seven()
    values = {i: {} for i in range(26401, 26433)}
    data = dict(rows=values, inputs=signature())
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, arm, row in pool.map(evaluate, [(s, a) for s in values for a in ('learn', 'review', 'known')]):
            values[i][arm] = row
            if arm == 'known':
                print(i, flush=True)
    result = analyze(data)
    (OUT/'sounder_repeat.json').write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')
    (OUT/'sounder_repeat_check.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
