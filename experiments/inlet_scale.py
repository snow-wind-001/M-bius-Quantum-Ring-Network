"""E23. Paired bridge interventions under hidden shifts on terminated Go interactions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_scale import Lesson, run
from mqr.studies.fjord_scale import BANDS, STEPS
from mqr.studies.inlet_scale_study import CONTROL, MAIN, Student

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/inlet_scale_plan.md'
FROZEN = ROOT/'mqr/studies/inlet_scale.py'
OUT = ROOT/'analysis/results/inlet_scale.json'
SEEDS = range(23601, 23633)
SWAPS = (20, 30, 32, 50, 52)
CROSS = tuple(i+j for i in SWAPS for j in (0, 1))
STAGES = {'P': range(10), 'Q': range(10, 20), 'firstQ': range(10, 13),
          'firstR': range(42, 45), 'R': range(42, 50),
          'shift': (*range(10, 13), *range(42, 45)),
          'after': range(22, 30), 'later': range(34, 42),
          'post': (*range(22, 30), *range(34, 42)),
          'cross': CROSS, 'mixed': range(54, 66)}


def arrangements(seed: int) -> tuple:
    """Matched worlds with identical one-way address marginals in each exchanged pair."""
    rng = random.Random(seed*81047)
    axes = [rng.sample(band, 10 if i == 2 else 8) for i, band in enumerate(BANDS)]
    for _ in range(100):
        a, b, c = (rng.sample(list(product(*(x[left:right] for x in axes))), size)
                   for left, right, size in ((0, 3, 26), (3, 6, 26), (6, 10, 14)))
        def shuffled(values):
            return rng.sample(values, len(values))
        full = (a[:10]+b[:10]+[a[10], b[10]]+shuffled(a[11:15]+b[11:15])+
                [a[15], b[15], a[16], b[16]]+shuffled(a[17:21]+b[17:21])+
                c[:8]+[a[21], c[8], b[21], c[9]]+shuffled(a[22:]+b[22:]+c[10:]))
        changed = list(full)
        for i in SWAPS:
            u, v = list(full[i]), list(full[i+1])
            k = rng.randrange(3)
            u[k], v[k] = v[k], u[k]
            changed[i], changed[i+1] = tuple(u), tuple(v)
        if len(set(changed)) == len(set(full)) == 66:
            return full, changed
    raise ArithmeticError('Conflicting intervention sample')


def course(seed: int, *, bridge: bool = True) -> tuple:
    triples = arrangements(seed)[int(bridge)]
    rng = random.Random(seed*90927)
    names = rng.sample(range(66), 66)
    known = [Lesson(f'v{j:02d}', 'X', lags, rng.randrange(2)) for j, lags in zip(names, triples)]
    blocks = []
    for i, t in enumerate(known):
        blocks.append(('new', [t]*STEPS))
        if i:
            blocks.append(('return', [rng.choice(known[:i])]*2))
    blocks.append(('mix', rng.sample(known, 66)+rng.sample(known, 66)))
    return known, blocks


def trace_stages(method: dict) -> None:
    ledger, summary = method['ledger'], method['summary']
    for name, indices in STAGES.items():
        for k in ('n80', 'paid', 'joint'):
            summary[name+'_'+k] = sum(ledger[j][k] for j in indices)/len(indices)


def simulate(item: tuple[int, bool]) -> tuple:
    seed, bridge = item
    _, record = run(seed, modes=MAIN if bridge else CONTROL, factory=Student,
                    curriculum=lambda s: course(s, bridge=bridge), sizes={'X': 66})
    for method in record['methods'].values():
        trace_stages(method)
    return seed, 'bridge' if bridge else 'ordinary', record


def summarize(rows: dict) -> dict:
    means, data = {}, {}
    for world, arms in (('bridge', MAIN), ('ordinary', CONTROL)):
        data[world] = {m: [r[world]['methods'][m]['summary'] for r in rows.values()] for m in arms}
        means[world] = {m: {k: np.mean([s[k] for s in arm]) for k in arm[0]}
                        for m, arm in data[world].items()}
    for row in rows.values():
        a, b = (row[w]['methods'] for w in ('bridge', 'ordinary'))
        for m in CONTROL:
            if a[m]['ledger'][:20] != b[m]['ledger'][:20]:
                raise ArithmeticError('A bridge affected earlier instruction')
        for j, (u, v) in enumerate(zip(a['soft']['ledger'], b['soft']['ledger'])):
            if u['name'] != v['name'] or (u['target'] != v['target']) != (j in CROSS):
                raise ArithmeticError('Inconsistent paired curricula')
    bridge, ordinary = data['bridge'], data['ordinary']
    def diff(a, b, c=None, d=None):
        def series(k):
            for i, (x, y) in enumerate(zip(a, b)):
                v = x[k]-y[k]
                if c is not None:
                    v -= c[i][k]-d[i][k]
                yield v
        return {k: paired(list(series(k))) for k in a[0]}
    return dict(plan=sha256(PLAN.read_bytes()).hexdigest(), prior=sha256(FROZEN.read_bytes()).hexdigest(),
                means=means, soft_minus={m: diff(bridge['soft'], bridge[m]) for m in MAIN[1:]},
                bridge_minus={m: diff(bridge[m], ordinary[m]) for m in CONTROL},
                change_minus={m: diff(bridge['soft'], ordinary['soft'], bridge[m], ordinary[m])
                              for m in CONTROL[1:]}, rows=rows)


def main() -> None:
    jobs = [(seed, bridge) for seed in SEEDS for bridge in (True, False)]
    rows = {s: {} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, world, row in pool.map(simulate, jobs):
            rows[seed][world] = row
            print(seed, world, row['methods']['soft']['summary']['paid'], flush=True)
    OUT.write_text(json.dumps(summarize(rows), allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

