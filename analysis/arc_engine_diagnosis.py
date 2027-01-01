"""Post hoc pre-update action analysis. No final classifier is tested on its own labels."""
from __future__ import annotations

import json

import numpy as np

from experiments import arc_engine as sim
from experiments import arc_engine_log as log
from experiments import arc_engine_log_score as second
from experiments import arc_engine_score as first
from experiments.dune_engine import AT, DATA, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import L,R,features


def examine(events: list, path: np.ndarray) -> np.ndarray:
    """Counts by action, all paid comparisons, and pairs with positive teacher scores."""
    counts = np.zeros((3,2),int)
    for (event, raw), w in zip(events, path[:-1], strict=True):
        x = features(raw)
        p = np.array(event['p'])
        a = np.array(event['choices'])
        margin = (x[R]-x[L]) @ w
        choose = (margin > 0) | ((margin == 0) & (a[R] < a[L]))
        strict = p[R] != p[L]
        correct = choose == (p[R] > p[L])
        for j, mask in enumerate((strict & (np.arange(len(L)) == 0), strict,
                                  strict & (p[R] > 0) & (p[L] > 0))):
            counts[j] += [(correct & mask).sum(),mask.sum()]
    return counts


def measure(simulation, score) -> dict:
    games = json.loads(simulation.OUT.read_text())
    result = json.loads(score.OUT.read_text())
    require(result['raw'] == digest(simulation.OUT),'raw')
    source = np.array(result['source'])
    users, _ = first.draw(source)
    totals = {k:[] for k in ('main','fresh','cold')}
    for seed in simulation.SEEDS:
        paths = games['streams'][str(seed)]['games']
        views = {k:[(e, first.observe(g['history'][:t],e['choices'])[0]) for g in group
                    for t, e in zip(AT,g['events'],strict=True)] for k,group in paths.items()}
        for arm in totals:
            student = score.replay(arm,views)
            events = views['fresh'] if arm == 'fresh' else views['main'][48:96]
            totals[arm].append(examine(events,student['b']))
    draws, report = {}, {}
    for arm, counts in totals.items():
        case = result['arms'][arm]
        bank = np.array(counts)
        action = case['episodes']['target']
        require(bank[:,0,0].sum()==action['correct'] and bank[:,0,1].sum()==action['strict'],
                'decision disagreement')
        draws[arm] = {key:(users @ bank[:,i,0])/(users @ bank[:,i,1])
                      for i,key in enumerate(('move','all','positive'))}
        draws[arm]['pretest'] = users @ np.array(case['curves']['b'])[:,:-1].mean(1)
        report[arm] = {k:first.interval(v) for k,v in draws[arm].items()}
        report[arm]['counts'] = bank.sum(0).tolist()
        if arm != 'main':
            report[arm+'_gap'] = {k:first.interval(draws['main'][k]-v) for k,v in draws[arm].items()}
    return report


if __name__ == '__main__':
    records = {'ridge':measure(sim,first),'logistic':measure(log,second)}
    save(DATA/'arc_engine_diagnosis.json',records)
    print(records)
