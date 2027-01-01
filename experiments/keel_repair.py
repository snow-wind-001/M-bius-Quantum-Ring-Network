"""E16 service trial. Cross higher capacity with per-key auditing on fresh streams."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments.keel_play import (ROOT, GoBoard, Task, closest, language, menu, markers,
                                   program, questions, test)
from mqr.studies.keel_review import Reviewer

SEEDS = tuple(range(16501,16533))
MODES = {'old':dict(broaden=False,per_key=False),'early':dict(per_key=False),
         'panel':dict(broaden=False),'review':{},'fixed':dict(width=8),
         'table':dict(mode='table'),'prior':dict(mode='prior')}
PLAN = ROOT/'analysis/keel_repair_plan.md'


def row(seed: int, items: list, mode: str, lang: dict, panel: list | None,
        each: bool = False) -> dict:
    a = Reviewer(lang.__getitem__,seed%4,**MODES[mode])
    hits, costs, lags, fixed, active, branch, size = [],[],[],[],[],[],[]
    learned = None
    for i,task in enumerate(items):
        if i%32==0:
            b = GoBoard(10)
            a.clear_board()
            offset = seed*1000000+(i//32)*1000
            for j in range(8):
                stone = menu(b,random.Random(offset+j),1)[0]
                b.play(stone)
                a.observe(stone)
        pair = tuple(menu(b,random.Random(offset+10+2*(i%32)),2))
        guess = a.offer(task.text,task.signal,pair)
        ok = guess.choice==task.answer(b.move_history,pair)
        b.play(pair[guess.choice])
        white = menu(b,random.Random(offset+11+2*(i%32)),1)[0]
        b.play(white)
        a.observe(pair[guess.choice])
        a.observe(white)
        step = a.settle(ok if guess.buy else None)
        if step in ('wake','reverse'):
            branch.append(i)
        if learned is None and (task.signal in a.lags and task.text in a.sides):
            learned = i+1
        hits.append(int(ok))
        costs.append(int(guess.buy))
        size.append(len(a.delay.rows))
        if i%32==31:
            b.play(100)
            b.play(100)
            if not b.game_over or len(b.move_history)!=74:
                raise ArithmeticError('Incomplete game')
        if not each and i%64==63:
            p = markers(a,panel)
            old = items[:8] if items[0]!=items[1] else items[:64:8]
            fixed.append(float(np.mean([test(a,t,p,frozen=True) for t in old])))
            active.append(float(np.mean([test(a,t,p) for t in old])))
            lags.append(len(a.lags))
    if sum(costs)!=a.paid:
        raise ArithmeticError('Price')
    if each:
        return dict(time=learned,paid=sum(costs),hit=sum(hits),width=len(a.delay.rows),
                    verified=a.lags.get(task.signal)==task.lag and a.sides.get(task.text)==task.sign)
    return dict(paid=np.sum(np.reshape(costs,(8,64)),axis=1).tolist(),
                hit=np.sum(np.reshape(hits,(8,64)),axis=1).tolist(),
                awake=branch,mean_width=float(np.mean(size)),fixed=fixed,active=active,lags=lags)


def run(seed: int) -> dict:
    lang = language()
    stages,_ = program(seed,'local')
    def tasks(mixed):
        return [g[i%8 if mixed else i//8] for g in stages for i in range(64)]
    panel = questions(seed)
    mono = {}
    for mode in ('old','review','fixed'):
        mono[mode] = [row(171000+seed,[Task('尽量靠近我标的位置。','竹影',lag,0,False)]*32,
                          mode,lang,None,True) for lag in range(8)]
    results = {kind:{m:row(seed,tasks(mixed),m,lang,panel) for m in MODES}
               for kind,mixed in [('interleaved',True),('blocks',False)]}
    return dict(seed=seed,single=mono,**results)


def summary(rows: list) -> dict:
    rng = np.random.default_rng(161691)
    boot = rng.integers(len(rows),size=(10000,len(rows)))
    def ci(x):
        return [float(x.mean()),*np.percentile(x[boot].mean(1),[2.5,97.5]).tolist()]
    out = {}
    for mode in ('old','review','fixed'):
        cases = [s['single'][mode] for s in rows]
        x = {k:np.array([[a[k] for a in r] for r in cases]) for k in ('paid','verified','hit')}
        out[mode] = dict(verified=int(x['verified'].sum()),paid=float(x['paid'].mean()),
                         hit=float(x['hit'].mean()/32), by_lag=x['verified'].sum(0).tolist(),
                         price_lag=x['paid'].mean(0).tolist())
    result = dict(single=out)
    for label in ('interleaved','blocks'):
        scores = {}
        for mode in MODES:
            d = [s[label][mode] for s in rows]
            scores[mode] = dict(hit=np.array([a['hit'] for a in d])/64,
                                paid=np.array([a['paid'] for a in d]))
        result[label] = {}
        for mode in MODES:
            d = [s[label][mode] for s in rows]
            hit,paid = scores[mode]['hit'],scores[mode]['paid']
            result[label][mode] = dict(acc=float(hit.mean()),cost=float(paid.mean()*8),
                    stages=hit.mean(0).tolist(),fees=paid.mean(0).tolist(),
                    delta=ci((scores['review']['hit']-hit).mean(1)),
                    price=ci((scores['review']['paid']-paid).sum(1)),
                    frozen=np.mean([a['fixed'] for a in d],axis=0).tolist(),
                    served=np.mean([a['active'] for a in d],axis=0).tolist(),
                    switches=float(np.mean([len(a['awake']) for a in d])))
    return result


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run,SEEDS))
    s = summary(rows)
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),summary=s,rows=rows)
    (ROOT/'analysis/results/keel_repair.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    print(s['single'])
    for label in ('interleaved','blocks'):
        for m,r in s[label].items():
            print(label,m,r['acc'],r['cost'],r['delta'],r['switches'])


if __name__=='__main__':
    main()
