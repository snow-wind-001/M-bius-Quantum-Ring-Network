"""E16 changing mapping study. No switch information is passed to the controller."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from experiments.keel_order import ROOT, ci, draw
from mqr.studies.keel_order import MAPS, PROFILES, concepts
from mqr.studies.keel_phase import CLASS, TRACE, STRATEGIES, Revision, unique

PLAN = ROOT/'analysis/keel_phase_plan.md'
STAGES = (0,0,0,1,1,0,0,2)
NAMES = ('initial','same','same','switch','same','switch','same','switch')


def run(seed: int) -> dict:
    rng = np.random.default_rng([seed,16056])
    maps = []
    for idx in rng.permutation(len(MAPS)).tolist():
        if not any(set(CLASS[idx]).intersection(CLASS[j]) for j in maps):
            maps.append(idx)
        if len(maps)==3:
            break
    if len(maps)!=3:
        raise ArithmeticError('Missing inequivalent maps')
    profiles = rng.integers(6,size=len(STAGES)).tolist()
    models = {k:Revision(k) for k in STRATEGIES}
    records = {k:[] for k in STRATEGIES}
    old = {k:[] for k in STRATEGIES}
    codebook = []
    for st,profile in zip(STAGES,profiles,strict=True):
        m = maps[st]
        train = [draw(rng,int(rng.integers(5,8)),set())[0] for _ in range(16)]
        tests = [draw(rng,12+j%5,set())[1] for j in range(12)]
        start = perf_counter()
        z = [concepts(p.x,'givens') for p in train]
        givens_ms = 1000*(perf_counter()-start)
        start = perf_counter()
        cheap = [concepts(p.x,'discrete') for p in train]
        discrete_ms = 1000*(perf_counter()-start)
        if not np.array_equal(cheap,z):
            raise ArithmeticError('A discrete query disagrees with the lifted bank')
        blind = np.concatenate([concepts(p.x,'givens') for p in tests])
        codebook.append(blind)
        goal = PROFILES[profile,np.concatenate([p.teacher_state[:,m] for p in tests])]
        for k,agent in models.items():
            start = perf_counter()
            settle_time = 0.
            agent.begin()
            paid = 0
            online = []
            for g,scores in zip(train,z,strict=True):
                a,j = agent.offer(scores)
                y = PROFILES[profile,g.teacher_state[:,m]]
                wait = perf_counter()
                verdict = g.settle(a,j,y)
                settle_time += perf_counter()-wait
                if verdict is not None:
                    agent.settle(verdict)
                    paid += 1
                online.append(float((a==y).mean()))
            if not agent.full[m,profile]:
                raise ArithmeticError('Excluded correct teacher from shadow')
            agent.seal()
            control_ms = 1000*(perf_counter()-start-settle_time)
            mask = agent.archive[-1]
            yhat = np.where(blind[:,mask].sum(1)>=0,1,-1)
            old[k].append(yhat)
            for panel,guard,h in zip(codebook,agent.archive,old[k],strict=True):
                if not np.array_equal(np.where(panel[:,guard].sum(1)>=0,1,-1),h):
                    raise ArithmeticError('Published behavior changed')
            records[k].append(dict(paid=paid,online=float(np.mean(online)),
                givens_ms=givens_ms,discrete_ms=discrete_ms,control_ms=control_ms,
                hit=float(np.mean(yhat==goal)),tests=agent.tests,reset=agent.reset,
                global_proof=unique(agent.full),resolved=unique(mask),
                wrong=bool(unique(mask) and np.any(CLASS[mask]!=CLASS[m,profile]))))
    return dict(seed=seed,maps=maps,profiles=profiles,runs=records)


def main() -> None:
    t0 = perf_counter()
    data = [run(seed) for seed in range(16381,16413)]
    stats = {}
    for group in ['total','same','switch','initial']:
        stats[group] = {}
        for k in STRATEGIES:
            runs = [[r for j,r in enumerate(row['runs'][k]) if group=='total' or NAMES[j]==group]
                    for row in data]
            ref = [[r for j,r in enumerate(row['runs']['cold']) if group=='total' or NAMES[j]==group]
                   for row in data]
            record = {}
            for key in runs[0][0]:
                x = np.array([[z[key] for z in sample] for sample in runs])
                record[key] = int(x.sum()) if key in ('tests','reset','resolved','wrong','global_proof') else float(x.mean())
                if key in ('paid','hit','online'):
                    y = np.array([[z[key] for z in sample] for sample in ref])
                    record[f'{key}_vs_cold'] = ci((x-y).mean(1))
            stats[group][k] = record
    multiplicity = np.unique(CLASS,return_counts=True)[1]
    result = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),seconds=perf_counter()-t0,
                  partitions=TRACE,classes=len(multiplicity),size=np.unique(multiplicity).tolist(),
                  summary=stats,streams=data)
    (ROOT/'analysis/results/keel_phase.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(TRACE,len(multiplicity),np.unique(multiplicity))
    for group in ('total','same','switch'):
        for k,r in stats[group].items():
            print(group,k,*(r[f] for f in ('paid','online','hit','tests','reset','global_proof',
                                          'resolved','wrong','paid_vs_cold')))


if __name__=='__main__':
    main()
