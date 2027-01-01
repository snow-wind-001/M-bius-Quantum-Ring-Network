"""Stop asking at fixed label counts but keep acting to the end of all games."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.sail_summary import paired
from experiments.shoal_dialogue import ROOT, OUT, game, inputs, schedule, seven
from mqr.studies.shoal_pilot import Pilot

PLAN = ROOT/'analysis/shoal_budget_plan.md'
ARMS = ('soft16','soft24','soft32','soft48','off24','off32','off48')
SEEDS = tuple(range(25601,25633))


class Capped(Pilot):
    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm[:-2])
        self.cap = int(arm[-2:])

    def receipt(self, correct: bool | None) -> None:
        super().receipt(correct)
        if not self.settled and self.n>=self.cap:
            self.finish()


def run(args: tuple[int,str]) -> tuple:
    seed,arm = args
    rows,panels = schedule(seed)
    s = Capped(arm)
    keys = seven()
    X = np.stack([[keys[w] for w in t.task.text] for t in rows])
    gold = np.array([c.task.lags for c in rows])
    log = []
    active = {}
    digest = sha256()
    for i,c in enumerate(rows):
        if c.kind=='change':
            active.pop(c.source,None)
        s.begin(X[i])
        path = [int(s.q==c.task.lags)]
        margins = []
        hits = 0
        for g in range(3):
            rec,h,flags = game(s,c.task,seed*500+i*3+g)
            digest.update(json.dumps(rec,separators=(',',':')).encode())
            margins.append(rec['margin'])
            path.extend(map(int,flags))
            hits += h
        assert s.n<=s.cap and s.n==len(path)-1
        s.finish()
        final = int(s.q==c.task.lags)
        now = dict(kind=c.kind,stage=c.stage,paid=s.n,online=hits/48,
                   first=path.index(1) if any(path) else 49,
                   stay=(max([j+1 for j,k in enumerate(path) if k==0],default=0)
                         if final and path[-1] else 49),
                   formal=final,miss=int(not any(path)),accepted=int(s.accepted),
                   error=int(s.accepted and not final),loss=0,margin=margins)
        active[i] = now
        log.append(now)
        ids = list(active)
        for v,p in zip(active.values(),(s.stored(X[ids])==gold[ids]).all(1),strict=True):
            v['loss'] = max(v['loss'],v['formal']-int(p))
    stats = dict(total=s.meter['paid'],protected=sum(t['loss']*t['accepted'] for t in log),
                 old_loss=sum(t['loss'] for t in log), errors=sum(t['error'] for t in log),
                 memory=s.size(),accepted=s.meter['accepted'])
    fresh = [x for x in log if x['kind'] in ('regular','exception')]
    for k in ('paid','online','formal','first','stay','miss'):
        stats[k] = np.mean([x[k] for x in fresh])
        for j in range(6):
            stats[f's{j}_{k}'] = np.mean([x[k] for x in fresh if x['stage']==j])
    for kind in ('same','change'):
        stats[kind] = np.mean([x['formal'] for x in log if x['kind']==kind])
    for k,panel in panels.items():
        mat = np.stack([[keys[w] for w in t.text] for t in panel])
        stats[k] = (s.stored(mat)==[t.lags for t in panel]).all(1).mean()
    return seed,arm,dict(summary=stats,ledger=log,digest=digest.hexdigest())


def main() -> None:
    seven()
    h = inputs()
    for p in (PLAN,Path(__file__),ROOT/'mqr/studies/shoal_pilot.py'):
        h[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    rows = {s:{} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for seed,m,v in pool.map(run,[(s,m) for s in SEEDS for m in ARMS]):
            rows[seed][m] = v
            if m=='off48':
                print(seed,flush=True)
    stats = {m:[v[m]['summary'] for v in rows.values()] for m in ARMS}
    aggregates = {m:{k:paired([r[k] for r in records]) for k in records[0]} for m,records in stats.items()}
    def contrasts(m,b):
        return {k:paired([x[k]-y[k] for x,y in zip(stats[m],stats[b],strict=True)]) for k in stats[m][0]}
    vs48 = {m:contrasts(m,'off48') for m in ARMS}
    equal = {m:contrasts(m,'off'+m[-2:]) for m in ARMS[1:4]}
    replace = {m:bool(v['total'][2]<0 and v['online'][1]>=-.01 and v['formal'][1]>=-.01
                      and aggregates[m]['protected'][0]==0) for m,v in vs48.items()}
    (OUT/'shoal_budget.json').write_text(json.dumps(dict(rows=rows,inputs=h,stats=aggregates,
              vs48=vs48,equal=equal,replace=replace),allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
