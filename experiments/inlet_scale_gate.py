"""Independent E23 follow-up, including role-wise degree-preserving permutations."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_scale import run
from experiments.inlet_scale import FROZEN, ROOT, STAGES, course, trace_stages
from mqr.studies.inlet_scale import prior
from mqr.studies.inlet_scale_gate import GATED, PLAIN, Selector, margins, relation_control, shuffled

PLAN = ROOT/'analysis/inlet_scale_gate_plan.md'
OUT = ROOT/'analysis/results/inlet_scale_gate.json'
SEEDS = range(23641, 23673)


def evaluate(item: tuple[int, bool]) -> tuple:
    s, bridge = item
    _, row = run(s, modes=GATED if bridge else PLAIN, factory=Selector,
                 curriculum=lambda seed: course(seed, bridge=bridge), sizes={'X': 66})
    for method in row['methods'].values():
        trace_stages(method)
        for label, indices in (('switch_one', (10, 42)), ('switch_two', (11, 12, 43, 44))):
            method['summary'][label] = float(np.mean([method['ledger'][j]['n80'] for j in indices]))
    if bridge:
        saved = set()
        log_ratio, changed = [], []
        for i, t in enumerate(row['methods']['soft']['ledger']):
            fake = shuffled(saved)
            if len(saved) != len(fake) or not np.array_equal(margins(saved), margins(fake)):
                raise ArithmeticError('Unmatched role frequencies')
            changed.append(len(saved-fake))
            j = t['target']//2
            actual = prior(saved)[j]
            log_ratio.append([float(np.log(actual/relation_control(saved, m)[j]))
                              for m in ('shuffled', 'frequency')])
            if t['code'] is not None:
                saved.add(t['code']//2)
        post = list(STAGES['post'])
        row['diagnostic'] = dict(changed=changed, log_ratio=log_ratio,
                                 post=np.mean(np.array(log_ratio)[post], axis=0).tolist(),
                                 post_changed=float(np.mean(np.array(changed)[post])))
    return s, 'bridge' if bridge else 'ordinary', row


def summarize(rows: dict) -> dict:
    means, delta = {}, {}
    for world, arms in (('bridge', GATED), ('ordinary', PLAIN)):
        data = {m: [r[world]['methods'][m]['summary'] for r in rows.values()] for m in arms}
        means[world] = {m: {k: np.mean([x[k] for x in group]) for k in group[0]}
                        for m, group in data.items()}
        comparisons = [('gate', 'soft')]
        if world == 'bridge':
            comparisons += [('soft', 'shuffled'), ('soft', 'frequency'), ('gate', 'flat')]
        else:
            comparisons += [('gate', 'matched')]
        delta[world] = {a+'_'+b: {k: paired([x[k]-y[k] for x, y in zip(data[a], data[b])])
                                   for k in data[a][0]} for a, b in comparisons}
    diagnostic = [r['bridge']['diagnostic'] for r in rows.values()]
    for row in rows.values():
        for name in ('gate', 'soft'):
            a, b = [row[w]['methods'][name]['ledger'] for w in ('bridge', 'ordinary')]
            if a[:20] != b[:20]:
                raise AssertionError('The intervention affected earlier instruction')
    return dict(plan=sha256(PLAN.read_bytes()).hexdigest(), prior=sha256(FROZEN.read_bytes()).hexdigest(),
                means=means, contrasts=delta, rows=rows,
                post_log_ratio=[paired([d['post'][k] for d in diagnostic]) for k in (0, 1)],
                post_changed=float(np.mean([d['post_changed'] for d in diagnostic])))


def main() -> None:
    jobs = [(s, b) for s in SEEDS for b in (True, False)]
    rows = {s: {} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for s, name, row in pool.map(evaluate, jobs):
            rows[s][name] = row
            print(s, name, row['methods']['gate']['summary']['paid'], flush=True)
    OUT.write_text(json.dumps(summarize(rows), allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

