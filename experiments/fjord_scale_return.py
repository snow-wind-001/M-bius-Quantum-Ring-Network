"""E22 independent students. Only novel compositions, no training on single addresses."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_scale import Lesson, ROOT, run
from mqr.studies.fjord_scale import BANDS, STEPS
from mqr.studies.fjord_scale_return import METHODS, Student

SEEDS = range(22641, 22673)
PLAN = ROOT/'analysis/fjord_scale_return_plan.md'
OUT = ROOT/'analysis/results/fjord_scale_return.json'
STAGES = dict(P=(0, 12), Q=(12, 24), back=(24, 36), bridge=(36, 40))


def schedule(seed: int) -> tuple:
    rng = random.Random(seed*81931)
    axes = [rng.sample(band, 6) for band in BANDS]
    p, q = [[x[i:i+3] for x in axes] for i in (0, 3)]
    left, right = list(product(*p)), list(product(*q))
    cross = sorted(set(product(*axes)).difference(left, right))
    a, b = rng.sample(left, 24), rng.sample(right, 12)
    triples = a[:12] + b + a[12:] + rng.sample(cross, 4)
    known = [Lesson(f'u{j:02d}', 'X', lags, rng.randrange(2))
             for j, lags in zip(rng.sample(range(40), 40), triples)]
    blocks = []
    for i, t in enumerate(known):
        blocks.append(('new', [t]*STEPS))
        if i:
            blocks.append(('return', [rng.choice(known[:i])]*2))
    blocks.append(('mix', rng.sample(known, 40)+rng.sample(known, 40)))
    return known, blocks


def evaluate(seed: int) -> tuple:
    _, row = run(seed, modes=METHODS, factory=Student, curriculum=schedule, sizes={'X': 40})
    for method in row['methods'].values():
        s = method['summary']
        for stage, (first, end) in STAGES.items():
            tasks = method['ledger'][first:end]
            for key in ('n80', 'joint', 'paid'):
                s[stage+'_'+key] = sum(t[key] for t in tasks)/len(tasks)
            s[stage+'_first'] = sum(t['n80'] for t in tasks[:3])/3
            s[stage+'_last'] = sum(t['n80'] for t in tasks[-3:])/3
    return seed, row


def summarize(rows: dict) -> dict:
    table = {m: [r['methods'][m]['summary'] for r in rows.values()] for m in METHODS}
    means = {m: {k: np.mean([s[k] for s in data]) for k in data[0]} for m, data in table.items()}
    def diff(a, b):
        return {k: paired([x[k]-y[k] for x, y in zip(table[a], table[b])])
                for k in sorted(set(means[a]).intersection(means[b]))}
    return dict(plan=sha256(PLAN.read_bytes()).hexdigest(), means=means, rows=rows,
                local_minus={m: diff('local', m) for m in METHODS if m != 'local'},
                local32_minus_plain=diff('local32', 'plain32'))


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = {}
        for seed, row in pool.map(evaluate, SEEDS):
            rows[seed] = row
            print(seed, row['methods']['local']['summary']['paid'], flush=True)
    OUT.write_text(json.dumps(summarize(rows), allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

