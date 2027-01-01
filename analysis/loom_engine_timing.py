"""Post hoc depth control. All arms replay only E32's fully paid student positions."""
from __future__ import annotations

import json

import numpy as np

from analysis.loom_engine_schedule import OUT as SCHEDULE, replay
from experiments import loom_engine as sim
from experiments import loom_engine_score as score
from experiments.arc_engine_score import interval, observe
from experiments.dune_engine import AT, DATA, ROOT, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.loom_engine import Learner, extend

OUT = DATA/'loom_engine_timing.json'


def fixed_turns(data: list, quotas: list, late: bool) -> dict:
    """Buy the first or last k actions, using only the shared lagged integer allowance."""
    pupil = Learner()
    weights, costs, steps, updates = [],[],[],[]
    for (j,rows),k in zip(data,quotas,strict=True):
        t = j//7
        if j%7==0:
            if t:
                pupil.protect(last=t==2)
            weights.append([pupil.w.copy()])
            costs.append([])
            steps.append([])
            updates.append([])
        for i,(x,event) in enumerate(rows):
            pay = i>=8-k if late else i<k
            before = pupil.updates
            step = 0.
            if pay:
                require(event['buy'],'full path label')
                step = pupil.learn(x,rank_receipt(event['p']))
            costs[-1].append(int(pay))
            steps[-1].append(step)
            updates[-1].append(pupil.updates-before)
            weights[-1].append(pupil.w.copy())
    return dict(w=np.array(weights),bills=np.array(costs),lengths=np.array(steps),updates=np.array(updates))


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    checks = json.loads(SCHEDULE.read_text())
    orders = np.array([raw['streams'][str(s)]['order'] for s in sim.SEEDS])
    groups = {k:[] for k in ('gate','first','last')}
    for i,seed in enumerate(sim.SEEDS):
        full = raw['streams'][str(seed)]['paths']['full']
        data = [(j,[(extend(observe(g['history'][:t],e['choices'])[0]),e)
                    for t,e in zip(AT,g['events'],strict=True)])
                for j,g in enumerate(full) if not g['review']]
        gate = replay(seed,data,'gate',None)
        require(gate['quotas']==checks['quotas']['gate'][i],'schedule')
        groups['gate'].append(gate)
        for arm in ('first','last'):
            groups[arm].append(fixed_turns(data,gate['quotas'],arm=='last'))
    exams = [score.Exam([raw['tests'][str(j)][d] for j in range(sim.N)]) for d in range(3)]
    users,samples = score.draw(orders)
    result = dict(raw=digest(sim.OUT),code=digest(ROOT/'analysis/loom_engine_timing.py'),
                  estimates={},differences={})
    reference = None
    for k,group in groups.items():
        values,_ = score.assessment(group,orders,exams,users,samples,'counterfactual')
        result['estimates'][k] = {q:interval(v) for q,v in values.items()}
        if reference is None:
            require(result['estimates'][k]==checks['estimates']['gate'],'baseline')
            reference = values
        else:
            result['differences'][k] = {q:interval(reference[q]-v) for q,v in values.items()}
        print(k,interval(values['end']),interval(reference['end']-values['end']),flush=True)
    save(OUT,result)


if __name__ == '__main__':
    main()
