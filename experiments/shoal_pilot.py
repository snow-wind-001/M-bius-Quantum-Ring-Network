"""E25. Can weak evidence bootstrap a strictly certified one-game student?"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from analysis.sail_summary import paired
from experiments.shoal_dialogue import OUT, ROOT, game, inputs, schedule, seven
from mqr.studies.shoal_pilot import Pilot

SEEDS = tuple(range(25401,25433))
MODES = ('soft','off','hard','permute','late')
PLAN = ROOT/'analysis/shoal_pilot_plan.md'


def run(args: tuple[int,str]) -> tuple:
    seed,m = args
    stream,panels = schedule(seed)
    a = Pilot(m)
    bank = seven()
    X = np.stack([[bank[w] for w in c.task.text] for c in stream])
    gold = np.array([c.task.lags for c in stream])
    rows, active = [], {}
    first = None
    digest = sha256()
    for i,c in enumerate(stream):
        if m=='late' and i<8:
            continue
        if c.kind=='change':
            active.pop(c.source,None)
        a.begin(X[i])
        guess = list(a.q)
        previous = a.stored(X[i:i+1])[0].tolist()
        log, hit, flags = game(a,c.task,seed*500+i*3)
        flags.insert(0,guess==list(c.task.lags))
        live = int(flags[-1])
        digest.update(json.dumps(log,separators=(',',':')).encode())
        bound = (1.88**a.n)*float(a.prior.max())
        if a.accepted and first is None:
            first = i+1
        if a.accepted:
            assert bound+1.e-9>=256*.995 and a.evidence>=math.log(256.)
        a.finish()
        if not a.accepted:
            assert previous==list(a.q)
        success = int(a.q==c.task.lags)
        entry = dict(i=i,stage=c.stage,kind=c.kind,paid=a.n,hit=hit,
                     first=flags.index(True) if any(flags) else 17,
                     stay=(max((j+1 for j,v in enumerate(flags) if not v),default=0)
                           if success and live else 17),
                     formal=success,trial=live,accepted=int(a.accepted),old=success,loss=0,
                     incorrect=int(a.accepted and not success),prior=float(a.prior.max()),
                     feasible=int(1.88**16*a.prior.max()>=256*.995),margin=log['margin'])
        rows.append(entry)
        active[i]=entry
        idx = list(active)
        for old,now in zip(active.values(),(a.stored(X[idx])==gold[idx]).all(axis=1),strict=True):
            old['old'] = int(now)
            old['loss'] = max(old['loss'],old['formal']-int(now))
    summary = dict(fee=sum(r['paid'] for r in rows),first_gate=first or 117,
                   any_gate=int(first is not None),drift=max(c.drift for c in a.channels),
                   errors=sum(r['incorrect'] for r in rows),accepted=sum(r['accepted'] for r in rows),
                   lost=sum(r['loss'] for r in rows),protected=sum(r['loss']*r['accepted'] for r in rows),
                   memory=a.size(),hints=sum(h.size() for h in a.hints),
                   wins=sum(r['margin']>0 for r in rows))
    for name,test in panels.items():
        x = np.stack([[bank[w] for w in t.text] for t in test])
        summary[name] = (a.stored(x)==[t.lags for t in test]).all(1).mean()
    for name,group in [('all',rows),('new',[r for r in rows if r['kind'] in ('exception','regular')]),
                       ('change',[r for r in rows if r['kind']=='change']),
                       ('same',[r for r in rows if r['kind']=='same'])]+[
                           (f's{j}',[r for r in rows if r['stage']==j and r['kind'] in ('regular','exception')])
                           for j in range(6)]:
        for k in ('first','stay','formal','trial','old','paid','feasible','accepted'):
            summary[name+'_'+k] = np.mean([r[k] for r in group])
        summary[name+'_online'] = np.mean([r['hit']/16 for r in group])
    return seed,m,dict(ledger=rows,summary=summary,digest=digest.hexdigest())


def main() -> None:
    seven()
    h = inputs()
    for p in (PLAN,Path(__file__),ROOT/'mqr/studies/shoal_pilot.py'):
        h[str(p.resolve().relative_to(ROOT))]=sha256(p.read_bytes()).hexdigest()
    rows = {s:{} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed,m,v in pool.map(run,[(s,m) for s in SEEDS for m in MODES]):
            rows[seed][m] = v
            if m=='late':
                print(seed,rows[seed]['soft']['summary']['accepted'],flush=True)
    summary = {m:[data[m]['summary'] for data in rows.values()] for m in MODES}
    mean = {m:{k:np.mean([p[k] for p in a]) for k in a[0]} for m,a in summary.items()}
    diff = {m:{k:paired([x[k]-y[k] for x,y in zip(summary['soft'],z)]) for k in z[0]}
            for m,z in summary.items() if m!='soft'}
    assert mean['off']['accepted']==0
    passed = (diff['off']['new_formal'][1]>0 and diff['off']['new_online'][1]>0
              and mean['soft']['protected']==0 and diff['off']['fee'][2]<0)
    (OUT/'shoal_pilot.json').write_text(json.dumps(dict(rows=rows,inputs=h,means=mean,soft_minus=diff,
             passed=bool(passed)),allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
