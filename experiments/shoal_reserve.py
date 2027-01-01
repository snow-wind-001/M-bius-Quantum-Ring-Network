"""Paired passive fallback on independent streams under two interruption budgets."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.sail_summary import paired
from experiments.shoal_study import OUT, ROOT, game, schedule
from experiments.shoal_dialogue import inputs, seven
from mqr.studies.shoal_reserve import Reserved

PLAN = ROOT/'analysis/shoal_reserve_plan.md'
SEEDS = tuple(range(25301, 25333))


def run(args: tuple[int,int,str]) -> tuple:
    seed, games, arm = args
    courses, panels = schedule(seed)
    keys = seven()
    X = np.stack([[keys[w] for w in t.task.text] for t in courses])
    targets = np.array([t.task.lags for t in courses])
    a = Reserved(arm)
    valid, ledger = [], []
    lost = np.zeros((2,len(courses)),dtype=bool)
    audit = sha256()
    retained = {}
    for i,c in enumerate(courses):
        if c.kind == 'change':
            valid.remove(c.source)
        a.begin(X[i])
        hit = 0
        for g in range(games):
            log,n,_ = game(a,c.task,seed*500+i*3+g)
            hit += n
            audit.update(json.dumps(log,separators=(',',':')).encode())
        a.finish()
        valid.append(i)
        # The raw student predictions drive every paid request and every lesson.
        direct = a.stored(X[valid])
        origin = i if c.source<0 else c.source
        if a.accepted:
            retained.pop(origin,None)
        else:
            retained.setdefault(origin,direct[-1].tolist())
        # Exact-key inference is evaluated independently; repeated keys may have new evidence.
        guarded = a.infer(X[valid])
        for j,k in enumerate(valid):
            key = k if courses[k].source<0 else courses[k].source
            assert np.array_equal(guarded[j],retained.get(key,direct[j]))
        assert np.array_equal(direct[-1], a.q)
        if c.source < 0:
            assert np.array_equal(direct[-1], guarded[-1])
        if a.accepted:
            assert np.array_equal(direct[-1], guarded[-1])
        current = np.stack([direct,guarded])
        ok = np.all(current==targets[valid],axis=2)
        ledger.append(dict(paid=a.n,accepted=int(a.accepted),kind=c.kind,hit=hit,
                           ok=ok[:,-1].astype(int).tolist(),active=valid.copy(),
                           raw=''.join(str(int(b)) for b in ok[0]),
                           protected=''.join(str(int(b)) for b in ok[1])))
        if len(valid)>1:
            initial = np.array([ledger[j]['ok'] for j in valid[:-1]]).T
            lost[:,valid[:-1]] |= (initial==1) & ~ok[:,:-1]
    end = {}
    for k,ts in panels.items():
        matrix = np.stack([[keys[w] for w in t.text] for t in ts])
        np.testing.assert_array_equal(a.infer(matrix),a.stored(matrix))
        end[k] = int(np.all(a.stored(matrix)==[t.lags for t in ts],axis=1).sum())
    stats = dict(paid=a.meter['paid'],approved=a.meter['accepted'],
                 online=sum(x['hit'] for x in ledger)/(games*16*len(ledger)),
                 peak=a.peak,held=len(a.held),released=a.meter['released'],size=a.size(),
                 edits=a.meter['edit'],**end)
    for j,name in enumerate(('raw','protected')):
        stats[name+'_loss'] = int(lost[j].sum())
        stats[name+'_worst'] = int(lost[j].any())
        stats[name+'_final'] = ok[j].mean()
        stats[name+'_improved'] = sum(bool(b and not ledger[k]['ok'][j]) for k,b in zip(valid,ok[j]))
        for group in ('same','change','new'):
            stats[name+'_'+group] = np.mean([x['ok'][j] for x in ledger if
                (x['kind'] in ('exception','regular') if group=='new' else x['kind']==group)])
    return seed,str(games),arm,dict(ledger=ledger,summary=stats,digest=audit.hexdigest())


def main() -> None:
    h = inputs()
    for p in (PLAN,Path(__file__),ROOT/'mqr/studies/shoal_reserve.py'):
        h[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    seven()
    rows = {n:{str(g):{} for g in (1,3)} for n in SEEDS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,g,m,d in pool.map(run,[(n,g,m) for n in SEEDS for g in (1,3) for m in ('edit','locked')]):
            rows[seed][g][m] = d
            if g=='3' and m=='locked':
                print(seed,flush=True)
    summary = {}
    for g in ('1','3'):
        x,y = [[v[g][m]['summary'] for v in rows.values()] for m in ('edit','locked')]
        delta = {k:paired([a[k]-b[k] for a,b in zip(x,y)]) for k in x[0]}
        cost = paired([a['protected_final']-a['raw_final'] for a in x])
        summary[g] = dict(edit={k:np.mean([a[k] for a in x]) for k in x[0]},
                          locked={k:np.mean([a[k] for a in y]) for k in x[0]},
                          delta=delta,passive_delta=cost,
                          passed=bool(delta['protected_change'][1]>0 and delta['protected_same'][1]>=-.01
                                      and np.mean([a['protected_worst'] for a in x])<=.01))
    (OUT/'shoal_reserve.json').write_text(json.dumps(dict(inputs=h,rows=rows,summary=summary),
                               allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
