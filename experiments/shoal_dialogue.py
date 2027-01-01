"""Cross fixed language encoders and question budgets on fresh teachers."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.shoal_study import OUT, ROOT, bank, game, hashes, schedule
from mqr.studies.shoal_agent import Revisable
from mqr.studies.shoal_loop_views import PRIOR, VIEWS, load
from mqr.studies.shoal_query import Dialogue, RidgeDialogue

PLAN = ROOT/'analysis/shoal_dialogue_plan.md'
ARMS = ('base','view','wide','edit','cold','late','local','ridge','table')
SEEDS = range(25201,25233)
seven = lru_cache(maxsize=1)(load)


def inputs() -> dict:
    h = hashes()
    for p in (PLAN, Path(__file__), PRIOR, VIEWS, ROOT/'mqr/studies/shoal_query.py',
              ROOT/'mqr/studies/shoal_loop_views.py'):
        h[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


def run(args: tuple[int,str]) -> tuple:
    seed,arm = args
    tasks, panels = schedule(seed)
    keys = bank() if arm in ('base','wide') else seven()

    def cue(t):
        return np.stack([keys[word] for word in t.text])
    if arm in ('base','view'):
        s = Revisable()
    elif arm=='ridge':
        s = RidgeDialogue('ridge')
    else:
        s = Dialogue('edit' if arm=='wide' else arm)
    exams = {k:(np.stack([cue(t) for t in ts]), np.array([t.lags for t in ts])) for k,ts in panels.items()}
    rows,blind,sizes = [],[],[]
    keep = {}
    X = np.stack([cue(t.task) for t in tasks])
    start = perf_counter()
    digest = sha256()
    for i, item in enumerate(tasks):
        if arm=='late' and i<8:
            continue
        if item.kind=='change':
            keep.pop(item.source, None)
        t = item.task
        e = s.meter['edit']
        s.begin(X[i])
        guess = list(s.q)
        correct = [guess==list(t.lags)]
        margins = []
        hits = 0
        for g in range(3):
            log,h,curve = game(s,t,seed*500+3*i+g)
            digest.update(json.dumps(log,separators=(',',':')).encode())
            hits += h
            correct.extend(curve)
            margins.append(log['margin'])
        s.finish()
        passed = int(s.q==t.lags)
        row = dict(i=i, stage=item.stage, kind=item.kind, source=item.source,
                   target=list(t.lags), start=guess, final_q=list(s.q), final=passed,
                   hit=hits, paid=s.n, margin=margins, curve=''.join(str(int(v)) for v in correct),
                   first=correct.index(True) if any(correct) else 49,
                   stay=(max([j+1 for j,v in enumerate(correct) if not v],default=0)
                         if passed and correct[-1] else 49), loss=0, retained=passed,
                   approved=int(s.accepted), edit=s.meter['edit']-e)
        keep[i] = row
        rows.append(row)
        for entry,pred in zip(keep.values(),s.stored(X[list(keep)]),strict=True):
            entry['retained'] = int(pred.tolist()==entry['target'])
            entry['loss'] = max(entry['loss'],entry['final']-entry['retained'])
        if i==len(tasks)-1 or item.stage!=tasks[i+1].stage:
            sizes.append(s.size())
            blind.append({k:[''.join(str(int(v)) for v in q) for q in (s.stored(x)==y)]
                          for k,(x,y) in exams.items()})
    return seed,arm,dict(ledger=rows,blind=blind,memory=sizes,elapsed=perf_counter()-start,
                         path=sum(c.path for c in s.channels),cost=dict(s.meter),
                         digest=digest.hexdigest(),drift=max(getattr(c,'drift',0.) for c in s.channels))


def main() -> None:
    h = inputs()
    assert set(seven())==set(bank())
    rows = {s:{} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed,m,result in pool.map(run, [(s,m) for s in SEEDS for m in ARMS]):
            rows[seed][m] = result
            if m==ARMS[-1]:
                print(seed,[a['cost']['paid'] for a in rows[seed].values()],flush=True)
    assert h==inputs()
    (OUT/'shoal_dialogue.json').write_text(json.dumps(dict(inputs=h,rows=rows),
                                  allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
