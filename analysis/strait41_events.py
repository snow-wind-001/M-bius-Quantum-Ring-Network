"""Exploratory contrasts of paired endpoint and event-aware errors by actual game events."""
from __future__ import annotations

import json
import numpy as np

from analysis.strait41_score import fields, picks, OUT, _interval
from experiments import strait41_data as data
from experiments.strait41_fit import digest
from mqr.studies.arc_engine import L, R


def main() -> None:
    rows = data.load('exam')
    points = np.array([r['points'] for r in rows])
    y = np.array([r['ownership'] for r in rows])
    tgt = fields(y,points,True)
    truth = picks(tgt,points,True)[3:]
    gap = np.abs(tgt[..., R]-tgt[..., L])[3:] / 12.e6
    path = OUT.with_suffix('.npz')
    assert digest(path)==json.loads(OUT.read_bytes())['arrays']
    with np.load(path,allow_pickle=False) as z:
        hit = {k:picks(fields(z[k+'_scores'],points),points)[3:]==truth for k in ('full','static')}
    fixed = hit['full'] & ~hit['static']
    spoiled = ~hit['full'] & hit['static']
    changed = np.empty((6,len(rows),120),bool)
    capture = np.zeros_like(changed)
    for j,row in enumerate(rows):
        b = data.env.GoBoard(10)
        moves = row['history']
        counts = [b.play(a).captures for a in moves]
        for t in (4,8):
            idx = slice(0,3) if t==4 else slice(3,6)
            recent = [v for v in moves[-t:] if v<100]
            r,c = divmod(points[j,:,None],10)
            u,v = divmod(np.array(recent)[None,:],10)
            near = (np.abs(r-u)+np.abs(c-v)<=1).any(1)
            changed[idx,j] = near[L] | near[R]
            capture[idx,j] = any(counts[-t:])
    rng = np.random.default_rng(411066)
    draws = np.vstack([np.ones(120),rng.multinomial(120, np.full(120,1/120),2500)])
    bins = dict(all=np.ones_like(changed),near=changed,distant=~changed,capture=capture,quiet=~capture,
                four=np.indices(truth.shape)[0]<3,eight=np.indices(truth.shape)[0]>=3,
                small=gap<.05,medium=(gap>=.05)&(gap<.2),large=gap>=.2)
    for j,name in enumerate(('random','heuristic','nearby')):
        bins[name] = np.broadcast_to((np.arange(len(rows))%3==j)[None,:,None],truth.shape)
    def per_opening(a):
        return a.reshape(6,120,3,120).sum((0,2,3))
    report = {}
    for k,group in bins.items():
        den = draws @ per_opening(group)
        change = draws@(per_opening(group&fixed)-per_opening(group&spoiled))
        out = np.divide(change,den,out=np.full_like(den,np.nan),where=den>0)
        report[k] = dict(n=int(group.sum()),fixed=int((fixed&group).sum()),
                         spoiled=int((spoiled&group).sum()),change=_interval(out),
                         accuracy={m:float(scores[group].mean()) for m,scores in hit.items()})
    result = OUT.with_name('strait41_events.json')
    if result.exists():
        assert json.loads(result.read_bytes())==report
    else:
        with result.open('x') as f:
            json.dump(report,f,indent=1,allow_nan=False)
    for k,row in report.items():
        print(k,row['n'],row['fixed']-row['spoiled'],np.round(np.array(row['change'])*100,3))


if __name__=='__main__':
    main()
