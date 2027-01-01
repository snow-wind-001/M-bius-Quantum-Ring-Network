"""Matched stress test of the assumption that the next family uses disjoint addresses."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_scale import Lesson, run
from experiments.inlet_scale import ROOT
from mqr.studies.fjord_scale import BANDS, STEPS
from mqr.studies.inlet_scale_gate import Selector

PLAN = ROOT/'analysis/inlet_scale_overlap_plan.md'
OUT = ROOT/'analysis/results/inlet_scale_overlap.json'
SEEDS = range(23701, 23725)
ARMS = ('gate', 'soft', 'flat')
WORLDS = ('disjoint', 'overlap')


def course(seed: int, overlap: bool) -> tuple:
    rng = random.Random(98123*seed)
    axes = [rng.sample(b, 6) for b in BANDS]
    a = [x[:3] for x in axes]
    b = [[x[0] if overlap else x[3], x[4], x[5]] for x in axes]
    # Local role (0,0,0) is the sole possible shared triple. Withhold it in both worlds.
    allowed = list(product(range(3), repeat=3))[1:]
    p, q = [list(product(*axis)) for axis in (a, b)]
    common = [p[1+allowed.index(item)] for item in rng.sample(allowed, 18)]
    unseen = [q[1+allowed.index(item)] for item in rng.sample(allowed, 10)]
    triples = common[:10]+unseen+common[10:]
    if len(set(triples)) != 28:
        raise AssertionError('Repeated combination')
    tasks = [Lesson(f'c{i:02d}', 'X', xyz, rng.randrange(2))
             for i, xyz in zip(rng.sample(range(28), 28), triples)]
    blocks = []
    for i, t in enumerate(tasks):
        blocks.append(('new', [t]*STEPS))
        if i:
            blocks.append(('return', [rng.choice(tasks[:i])]*2))
    blocks.append(('mix', rng.sample(tasks, 28)+rng.sample(tasks, 28)))
    return tasks, blocks


def evaluate(item: tuple[int, str]) -> tuple:
    seed, world = item
    _, row = run(seed, modes=ARMS, factory=Selector, sizes={'X': 28},
                 curriculum=lambda s: course(s, world == 'overlap'))
    groups = dict(start=(10, 13), one=(10, 11), two=(11, 13), Q=(10, 20), back=(20, 28))
    for obj in row['methods'].values():
        for group, (a, b) in groups.items():
            for key in ('n80', 'joint', 'paid'):
                obj['summary'][group+'_'+key] = sum(t[key] for t in obj['ledger'][a:b])/(b-a)
    return seed, world, row


def summarize(rows: dict) -> dict:
    for r in rows.values():
        for m in ARMS:
            a, b = [r[w]['methods'][m]['ledger'] for w in WORLDS]
            if a[:10] != b[:10] or any(x['target'] != y['target'] for x, y in zip(a[20:], b[20:])):
                raise AssertionError('Unmatched source or return')
    means, contrast = {}, {}
    for w in WORLDS:
        data = {m: [r[w]['methods'][m]['summary'] for r in rows.values()] for m in ARMS}
        means[w] = {m: {k: np.mean([x[k] for x in arm]) for k in arm[0]} for m, arm in data.items()}
        contrast[w] = {m: {k: paired([x[k]-y[k] for x, y in zip(data['gate'], data[m])])
                           for k in means[w][m]} for m in ('soft', 'flat')}
    interaction = {}
    for m in ('soft', 'flat'):
        effects = []
        for row in rows.values():
            gaps = []
            for w in WORLDS:
                methods = row[w]['methods']
                gaps.append(methods['gate']['summary']['start_n80']-
                            methods[m]['summary']['start_n80'])
            effects.append(gaps[1]-gaps[0])
        interaction[m] = paired(effects)
    return dict(plan=sha256(PLAN.read_bytes()).hexdigest(), means=means, gate_minus=contrast,
                interaction=interaction, rows=rows)


def main() -> None:
    rows = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, world, row in pool.map(evaluate, [(s, w) for s in SEEDS for w in WORLDS]):
            rows[seed][world] = row
            print(seed, world, flush=True)
    OUT.write_text(json.dumps(summarize(rows), allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

