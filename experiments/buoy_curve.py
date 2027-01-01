"""Matched future E and F, isolated from each other at every old-student checkpoint."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing

import numpy as np

from analysis.buoy_summary import interval
from experiments import buoy_role as study
from experiments.buoy_text import ROOT, DATA, SEEDS
from experiments.buoy_online import digest, packed
from mqr.studies.buoy_role import RoleReader

CLOCKS = (0,8,16,24,32,64,72,80,96)
PLAN = ROOT/'analysis/buoy_curve_plan.md'


def study_one(seed: int) -> dict:
    ref = json.loads((DATA/f'buoy_role_{seed}.json').read_text())['runs']['warm']['steps']
    _,train,test,items,meta = study.setup(seed)
    rng = np.random.default_rng([seed,19635])
    perm = [rng.permutation(32) for _ in train]
    source,rows = RoleReader('warm'),{}
    for n in range(97):
        if n in CLOCKS:
            trials = [(str(n),'warm')]
            if n==96:
                trials += [('words','lexical'),('prototype','neural'),('reset','cold')]
            for name,mode in trials:
                probes = []
                for label,start in [('E',96),('F',104)]:
                    copy = deepcopy(source)
                    copy.mode = mode
                    marks = [study.evaluate(copy,test[label],items)[0]]
                    paid = [0]
                    hits = []
                    for i in range(start,start+8):
                        q,scores,_,ep,follow,y,target,text = train[i]
                        j,row,phase = copy.offer(items[text],scores,perm[i])
                        a = scores[j]
                        game = ep.fork()
                        game.play(a)
                        b,_ = game.reply()
                        game.finish(follow[np.arange(32),b])
                        verdict = game.feedback(y,np.arange(32)==(-1 if row is None else row))
                        if game.complete!=32 or len(verdict)!=int(row is not None):
                            raise ValueError('Incomplete episode')
                        if verdict:
                            copy.settle(verdict[0])
                        if n==96 and mode=='warm' and label=='E':
                            if row!=ref[i]['row'] or packed(a)!=ref[i]['action']:
                                raise ValueError('Same-prefix branch changed')
                        paid.append(copy.paid-source.paid)
                        marks.append(study.evaluate(copy,test[label],items)[0])
                        hits.append(int((a==y).sum()))
                    n80 = next((c for c,m in zip(paid,marks) if m>=.8),9)
                    probes.append(dict(task=label,curve=marks,cost=paid,hits=hits,paid=paid[-1],
                            n80=n80,miss=int(n80==9),online=sum(hits)/256,route=marks[-1],zero=marks[0]))
                rows[name] = dict(prefix=source.paid,registered=len(source.prototypes),probes=probes)
        if n==96:
            break
        q,scores,_,_,_,_,_,text = train[n]
        j,row,phase = source.offer(items[text],scores,perm[n])
        if ref[n]['row']!=row or ref[n]['action']!=packed(scores[j]):
            raise ValueError('Parent trade changed')
        if row is not None:
            source.settle(ref[n]['correct'])
    if rows['0']['probes']!=rows['reset']['probes']:
        raise ArithmeticError('Reset retained information')
    for i,j in [('32','64'),('80','96')]:
        if rows[i]['probes']!=rows[j]['probes']:
            raise ArithmeticError('Unpaid returns affected future probes')
    return dict(**meta,rows=rows)


def main() -> None:
    study.FEATURES = study.load_all()
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as p:
        records = list(p.map(study_one,SEEDS))
    totals,diffs = {},{}
    def panels(name: str,field: str):
        return np.array([[v[field] for v in r['rows'][name]['probes']] for r in records])
    for k in records[0]['rows']:
        fields = ('paid','n80','miss','online','route','zero')
        totals[k] = {f:float(panels(k,f).mean()) for f in fields}
        totals[k]['prior'] = sum(r['rows'][k]['prefix'] for r in records)
        diffs[k] = {f:interval((panels('96',f)-panels(k,f)).mean(1)) for f in fields}
        print(k,*(round(v,5) for v in totals[k].values()),np.round(diffs[k]['paid'],4))
    out = dict(totals=totals,diffs=diffs,records=records,plan=digest(PLAN.read_bytes()))
    (ROOT/'analysis/results/buoy_curve.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()

