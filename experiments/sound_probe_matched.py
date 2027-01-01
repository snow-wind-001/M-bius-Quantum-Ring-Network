"""Post-hoc common 48 receipt fork after eight stages. No forced labels."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import random

import numpy as np

from experiments.sound_probe import (
    Exam, MAIN, Navigator, OUT as PREVIOUS, ROOT, SEEDS, check, course, language, make_tasks,
    score, signature, stage,
)

PLAN = ROOT/'analysis/sound_probe_matched_plan.md'
LOCK = '69c125bb383a421b5c1e8551f6adc845172d07d262e06460b438b75e14e595aa'
OUT = ROOT/'analysis/results/sound_probe_matched.json'


def matched(seed: int, domain: str, parent: Navigator, panel: Exam, cap: int = 48) -> dict:
    tests, order, noise = make_tasks(seed, domain)
    fingerprint = signature(parent)
    rows = {}
    for key, tasks in tests.items():
        rows[key] = {}
        for arm in ('shared', 'literal'):
            student = deepcopy(parent)
            student.mode = arm
            result = stage(student, tasks, order, noise, seed+19000, 0, panel, cap)
            check(result['new'] == cap, 'budget unfilled')
            rows[key][arm] = result
    check(signature(parent) == fingerprint, 'contaminated snapshot')
    return rows


def stream(args: tuple) -> tuple:
    seed, domain, expected = args
    p = Navigator(language().__getitem__, 'shared', phase=seed%1280)
    panel = Exam(seed)
    stages, orders, test = course(seed, domain)
    rng = random.Random(seed*180031)
    for i in range(8):
        noise = [rng.random() < .06 for _ in range(128)]
        run = stage(p, stages[i], orders[i], noise, seed, 128*i, panel)
        check(all(run[k] == expected['stages'][i][k] for k in ('hits', 'buys')), 'prefix')
    check(score(p, test, panel) == expected['hold'][8], 'held probe')
    return seed, domain, matched(seed, domain, p, panel)


def main() -> None:
    check(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'matched plan')
    previous = json.loads(PREVIOUS.read_text())
    domains = ('cyclic', 'irregular')
    minimum = min(v['min_paid'] for domain in domains for task in previous[domain].values()
                  for v in task['arms'].values())
    check((minimum-1)//16 == 3, 'budget choice')
    original = json.loads(MAIN.read_text())
    jobs = [(s, d, original[d][str(s)]['shared']) for d in domains for s in SEEDS]
    rows = {d: {} for d in domains}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for s, d, item in pool.map(stream, jobs):
            rows[d][s] = item
    report = dict(plan=LOCK, original_minimum=minimum, streams=rows)
    n = len(SEEDS)
    w = np.random.default_rng(18468).multinomial(n, np.full(n, 1./n), size=10000)/n
    for domain in domains:
        result = {}
        for task in ('held', 'novel'):
            result[task] = {}
            for key in ('new', 'prior', 'outcome', 'start', 'end', 'reached', 'n80', 'black'):
                arr = np.array([[row[task][arm][key] for row in rows[domain].values()]
                                for arm in ('shared', 'literal')])
                delta = arr[0]-arr[1]
                result[task][key] = dict(means=arr.mean(1).tolist(),
                                         difference=[float(delta.mean()), *np.quantile(
                                             w @ delta, [.025, .975]).tolist()])
        report[domain] = result
        print(domain, result['held']['outcome'], result['novel']['outcome'])
    OUT.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
