"""Final E21 paired test with 96 separately drawn curricula and held-out old behaviors."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_study import DATA, ROOT, KEYS, TEXT, digest, sequence, setup, summary, exam
from mqr.studies.estuary_agent import Diagnostic

PLAN = ROOT/'analysis/estuary_confirm_plan.md'
OUT = DATA/'estuary_confirm.json'
SEEDS = range(21401,21497)


def check_final(p: Diagnostic, record: dict, tasks: list, panel: np.ndarray) -> dict:
    old = {v['name']:v for v in record['lessons'] if v['phase'] in range(4) and v['role']!='noise'}
    data = []
    for role,text,far,rule,name,phase in tasks:
        if name not in old or phase==4:
            continue
        v = old[name]
        if name in p.bank.locations:
            p.bank.wake(name)
            score = exam(p.bank.read(),panel,rule,far)
            status = 'kept'
        elif name in p.drafts:
            score = exam(p.drafts[name][1].state.signed,panel,rule,far)
            status = 'draft'
        else:
            score,status = .5,'lost'
        if status!='lost' and score!=v['end']:
            raise ArithmeticError('Retained ability changed')
        data.append((status,score,v['end']))
    if len(data)!=64:
        raise ArithmeticError('Missing exam')
    return dict(lost=sum(s=='lost' for s,_,_ in data),draft=sum(s=='draft' for s,_,_ in data),
                end=np.mean([q for _,q,_ in data]),drop=np.mean([max(0.,g-q) for _,q,g in data]),
                worst=max([0.]+[g-q for _,q,g in data]))


def run(seed: int) -> tuple:
    args = setup(seed)
    results = {}
    for arm in ('joint','cold'):
        p = Diagnostic()
        row = sequence(seed,arm,*args,factory=lambda *x,**kw:p)
        row['final'] = check_final(p,row,args[2],args[3])
        results[arm] = row
    print(seed,flush=True)
    return seed,results


def analysis(rows: dict) -> dict:
    out = summary(rows)
    registry = {}
    for arm in ('joint','cold'):
        people = [r[arm] for r in rows.values()]
        lessons = [[v for v in x['lessons'] if v['phase'] in range(4) and v['role']!='noise']
                   for x in people]
        base = {k:np.mean([p['final'][k] for p in people]) for k in people[0]['final']}
        base.update(admitted=sum(t['admit'] for row in lessons for t in row),
                    false=sum(t['admit'] for p in people for t in p['lessons'] if t['role']=='noise'),
                    drift=max(max(p['errors']+[p['drift']]) for p in people),
                    earliest=[[q['n80'] for q in row] for row in lessons],
                    fees=[[np.mean([q['paid'] for q in row if q['phase']==i and q['role']=='reuse'])
                           for i in range(4)] for row in lessons])
        registry[arm] = base
    cold,joint = registry['cold'],registry['joint']
    a,b = np.array(cold.pop('earliest')),np.array(joint.pop('earliest'))
    u,v = np.array(cold.pop('fees')),np.array(joint.pop('fees'))
    both = (a<=32)&(b<=32)&(a>0)
    extra = dict(final=registry,stages=[paired(d) for d in (u-v).T],
                 improvement=paired((u-v)[:,-1]-(u-v)[:,0]),warm=v.mean(0).tolist(),
                 cold=u.mean(0).tolist(),eligible=int(both.sum()),gain=float(((a[both]-b[both])/a[both]).mean()),
                 positive=int(sum(p['joint']['paid']-sum(t['paid'] for t in p['joint']['lessons'][-8:])<
                                  p['cold']['paid']-sum(t['paid'] for t in p['cold']['lessons'][-8:])
                                  for p in rows.values())),
                 rates={i:[int((x<=i).sum()) for x in (a,b)] for i in (0,4,8,12,16,24,32)})
    out['extra'] = extra
    return out


def main() -> None:
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = dict(pool.map(run,SEEDS))
    report = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),rows=rows,summary=analysis(rows))
    OUT.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
