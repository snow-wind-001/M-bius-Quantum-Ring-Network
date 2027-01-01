"""Recount E32 physical and per-student costs, distinguishing zero-shot and paid success."""
from __future__ import annotations

import json

import numpy as np

from experiments import loom_engine as run
from experiments import loom_engine_score as score
from experiments.dune_engine import DATA, digest, require
from experiments.reef_engine_dev import save

OUT = DATA/'loom_engine_cost.json'


def audit_curve(trial: dict, bills: list) -> tuple:
    """No hidden label on skipped steps. Passage times counted by paid receipts."""
    current = trial['earned']
    for pos,buy in enumerate(bills):
        if not buy:
            require(current[pos]==current[pos+1],'unpaid change')
    count = np.r_[0,np.cumsum(bills)]
    first = next((int(count[i]) for i,x in enumerate(current) if x>=.8),49)
    stable = next((int(count[i]) for i in range(49) if min(current[i:])>=.8),49)
    require((first,stable,sum(bills))==(trial['first'],trial['stable'],trial['paid']),'crossing')
    return first,stable


def cost_report(courses: list) -> dict:
    """Group by stage. Sums include all students, never only the successful trials."""
    output = []
    for t in range(3):
        values = [s[t] for s in courses]
        paid = [v['paid'] for v in values]
        prior = [sum(v['paid'] for v in s[:t]) for s in courses]
        start = np.array([v['earned'][0] for v in values])
        end = np.array([v['earned'][-1] for v in values])
        first = np.array([v['first'] for v in values])
        stable = np.array([v['stable'] for v in values])
        output.append(dict(paid=paid,prior=prior,cumulative=(np.array(paid)+prior).tolist(),
                           passed=int((first<49).sum()),at_start=int((start>=.8).sum()),
                           stable=int((stable<49).sum()),always=int((stable==0).sum()),
                           newly_stable=int(((start<.8)&(stable<49)).sum()),
                           fell_below=int(((start>=.8)&(end<.8)).sum()),
                           transient_only=int(((first<49)&(stable==49)).sum()),
                           stable_cost_with_prior=[None if v==49 else int(v+p)
                                                   for v,p in zip(stable,prior,strict=True)]))
    return output


def relative(a: list,b: list) -> dict:
    output = {}
    for field in ('first','stable'):
        x,y = [np.array([[q[field] for q in s[1:]] for s in data]) for data in (a,b)]
        ok = (x<49)&(y<49)&(y>0)
        output[field] = dict(valid=int(ok.sum()),rate=float((1.-x[ok]/y[ok]).mean()) if ok.any() else None,
                             both_fail=int(((x==49)&(y==49)).sum()),
                             main_only=int(((x<49)&(y==49)).sum()),
                             other_only=int(((x==49)&(y<49)).sum()),
                             both_pass=int(((x<49)&(y<49)).sum()))
    return output


def main() -> None:
    raw = json.loads(run.OUT.read_text())
    result = json.loads(score.OUT.read_text())
    require(result['raw']==digest(run.OUT),'archive mismatch')
    totals = dict(paid=0,review=0,skipped=0,exam=3*run.N,completed=0)
    limit = []
    for i,seed in enumerate(run.SEEDS):
        paths = raw['streams'][str(seed)]['paths']
        for path in paths.values():
            for g in path:
                require(g['history'][-2:]==[100,100],'completion')
                totals['completed'] += 1
                for e in g['events']:
                    if e['p'] is None:
                        require(not e['buy'] and not g['review'] and e['step']==0.,'unpaid')
                        totals['skipped'] += 1
                    elif e['buy']:
                        require(not g['review'],'paid review')
                        totals['paid'] += 1
                    else:
                        require(g['review'] and e['step']==0.,'audit')
                        totals['review'] += 1
        for arm in run.ARMS:
            path = paths[arm] if arm!='fresh' else paths['full'][:7]+paths['fresh']
            for t in range(3):
                block = path[7*t:7*t+6]
                bills = [int(e['buy']) for g in block for e in g['events']]
                audit_curve(result['trials'][arm][i][t],bills)
        limit.append([g['quota'] for g in paths['active'] if not g['review']])
    require(sum(totals[k] for k in ('paid','review','exam'))==result['teacher_calls'],'teacher ledger')
    limits = np.array(limit)
    changes = np.diff(limits,axis=1)
    summaries = {arm:cost_report(trials) for arm,trials in result['trials'].items() if arm!='hold'}
    target = result['trials']['active']
    relative_costs = {a:relative(target,result['trials'][a]) for a in ('fresh','full','random','matched')}
    domains = {}
    for d in range(3):
        domains[str(d)] = {}
        for arm, trials in result['trials'].items():
            tests = [row for student in trials for row in student[1:] if row['domain']==d]
            domains[str(d)][arm] = dict(n=len(tests),end=float(np.mean([v['earned'][-1] for v in tests])),
                                       paid=float(np.mean([v['paid'] for v in tests])),
                                       stable=sum(v['stable']<49 for v in tests))
    counts = limits.reshape(-1,3,6).sum(2)
    report = dict(raw=digest(run.OUT),scores=digest(score.OUT),totals=totals,
                  quotas=limit,increases=int((changes>0).sum()),decreases=int((changes<0).sum()),
                  strictly_decreasing=int((np.diff(counts,axis=1)<0).all(1).sum()),
                  average_paid=counts.mean(0).tolist(),summaries=summaries,
                  domains=domains,relative=relative_costs)
    save(OUT,report)
    print(totals,report['average_paid'],report['strictly_decreasing'])
    print(relative_costs)


if __name__ == '__main__':
    main()
