"""Exploratory E31 cost check. Rescale weak supervision, without new purchases."""
from __future__ import annotations

import json

import numpy as np

from experiments import arc_engine as sim
from experiments import arc_engine_log as log
from experiments import arc_engine_score as score
from experiments.dune_engine import AT, DATA, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import Ranker, features, rank_receipt
from mqr.studies.arc_engine_log import LogRanker


def audit(module, learner) -> dict:
    raw = json.loads(module.OUT.read_text())
    students = [raw['streams'][str(seed)] for seed in module.SEEDS]
    source = np.array([s['source'] for s in students])
    users, panels = score.draw(source)
    tests = [raw['tests'][str(j)] for j in range(sim.N)]
    exams = [score.Exam([pair[d] for pair in tests]) for d in (0,1)]
    methods = ('card', 'one', 'one_x12', 'one_x120')
    hits = {k:[] for k in methods}
    for student in students:
        ds = []
        for g in student['games']['main'][:6]:
            for t,e in zip(AT,g['events'],strict=True):
                x,_ = score.observe(g['history'][:t],e['choices'])
                ds.append((features(x),e))
        for k,scale in zip(methods,(1,1,12,120),strict=True):
            model = learner()
            model.precision *= scale
            model.rhs *= scale
            weights = []
            for j,(x,e) in enumerate(ds,1):
                p,q = e['p'][:2]
                label = int(q > p)-int(q < p)
                step = model.learn(x, rank_receipt(e['p']) if k == 'card' else label)
                require(k != 'card' or step == e['step'], 'step')
                if j in (1,32,48):
                    weights.append(model.w.copy())
            counts, _ = exams[student['source']].correct(np.array(weights),False)
            hits[k].append(counts)
    draws = {}
    for k in methods:
        arr = np.array(hits[k])
        rates = np.zeros((len(users),3))
        for d in (0,1):
            ix = np.flatnonzero(source == d)
            count = panels @ exams[d].strict.sum(1)
            numerator = np.einsum('rt,sjt->rsj',panels,arr[ix],optimize=True)
            rates += (numerator*users[:,ix,None]).sum(1)/count[:,None]
        draws[k] = rates
    return dict(raw=digest(module.OUT), scores={k:[score.interval(v) for v in a.T]
                for k,a in draws.items()}, same_64_bits={
                k:score.interval(draws['card'][:,0]-a[:,1]) for k,a in draws.items() if k != 'card'})


if __name__ == '__main__':
    result = dict(ridge=audit(sim,Ranker), logistic=audit(log,LogRanker))
    save(DATA/'arc_engine_fees.json',result)
    print(result)
