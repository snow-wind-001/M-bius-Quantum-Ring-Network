"""Supplementary schedule study on the fully paid E32 trajectory. No teacher client."""
from __future__ import annotations

import json

import numpy as np

from experiments import loom_engine as sim
from experiments import loom_engine_score as score
from experiments.arc_engine_score import interval, observe
from experiments.dune_engine import AT, DATA, ROOT, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.loom_engine import Learner, Schedule, extend

PLAN = ROOT/'analysis/loom_engine_schedule_plan.md'
LOCK = 'a8d9578f369d87b41eaf96af0cdb347ac2d047b50cd0091571cebc942df1e0a2'
OUT = DATA/'loom_engine_schedule.json'
FIXED = {'flat':[5,5,5],'early':[7,5,3],'late':[3,5,7]}


def replay(seed: int, data: list, mode: str, shared: list | None) -> dict:
    """Charge only selected labels, but retain the original full-buy board sequence."""
    pupil = Learner()
    schedule = Schedule()
    weights, bills, quotas, lengths, updates = [],[],[],[],[]
    for j,rows in data:
        t = j//7
        if j%7==0:
            if t:
                pupil.protect(last=t==2)
            weights.append([pupil.w.copy()])
            bills.append([])
            lengths.append([])
            updates.append([])
        if mode in FIXED:
            k = FIXED[mode][t]
        elif mode=='random':
            k = shared[len(quotas)]
        else:
            k = schedule.k
        selected = sim.pick_times(k,seed,j)
        recent,used = [],0
        for i,(x,e) in enumerate(rows):
            if mode=='gate':
                uncertainty,merit = pupil.utility(x)
                recent.append((uncertainty,merit))
                pay = schedule.buy(merit,used,i)
            else:
                pay = i in selected
            before = pupil.updates
            step = 0.
            if pay:
                require(e['buy'] and e['p'] is not None,'missing full-buy label')
                step = pupil.learn(x,rank_receipt(e['p']))
            weights[-1].append(pupil.w.copy())
            bills[-1].append(int(pay))
            lengths[-1].append(step)
            updates[-1].append(pupil.updates-before)
            used += int(pay)
        if recent:
            schedule.finish(recent)
        require(used==k,'quota')
        quotas.append(k)
    return dict(w=np.array(weights),bills=np.array(bills),updates=np.array(updates),
                lengths=np.array(lengths),quotas=quotas)


def main() -> None:
    require(digest(PLAN)==LOCK,'changed supplement')
    archive = json.loads(sim.OUT.read_text())
    orders = np.array([archive['streams'][str(s)]['order'] for s in sim.SEEDS])
    rows = {a:[] for a in ('gate','random',*FIXED)}
    for seed in sim.SEEDS:
        full = archive['streams'][str(seed)]['paths']['full']
        data = []
        for j,g in enumerate(full):
            if g['review']:
                continue
            profiles = [(extend(observe(g['history'][:t],e['choices'])[0]),e)
                        for t,e in zip(AT,g['events'],strict=True)]
            data.append((j,profiles))
        for mode in rows:
            source = rows['gate'][-1]['quotas'] if mode=='random' else None
            trial = replay(seed,data,mode,source)
            if mode in FIXED:
                require(sum(trial['quotas'])==90,'fixed budget')
            rows[mode].append(trial)
    exams = [score.Exam([archive['tests'][str(j)][d] for j in range(sim.N)]) for d in range(3)]
    users,samples = score.draw(orders)
    result = dict(plan=LOCK,raw=digest(sim.OUT),code=digest(ROOT/'analysis/loom_engine_schedule.py'),
                  estimates={},quotas={},differences={})
    reference = None
    for mode,group in rows.items():
        metrics,_ = score.assessment(group,orders,exams,users,samples,'counterfactual')
        result['estimates'][mode] = {k:interval(v) for k,v in metrics.items()}
        result['quotas'][mode] = [r['quotas'] for r in group]
        if reference is None:
            reference = metrics
        else:
            result['differences'][mode] = {k:interval(reference[k]-v) for k,v in metrics.items()}
        print(mode,interval(metrics['end']),interval(metrics['total']),flush=True)
    save(OUT,result)


if __name__ == '__main__':
    main()
