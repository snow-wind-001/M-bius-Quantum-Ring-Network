"""Post-hoc pooled joint accuracy. Preserve the observed prevalence of conflict pairs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.pier_engine_check import AT, BASE, M, digest, fit, observation, training
from experiments.arc_engine_score import interval
from experiments.pier_engine_score import draw
from experiments.reef_engine_dev import save
from mqr.studies.harbor_engine import Field

OUT = BASE/'pier_engine_combined.json'


def final(paths: dict) -> dict:
    src = training(paths['common'],True)
    dst = training(paths['main'],False)
    w,h,_ = fit(src,np.eye(106)[0],.01*np.eye(106))
    v = src[0][:,1]-src[0][:,0]
    kept = v[(v@w)*src[1][:,0]>0]
    c = np.column_stack([kept[np.argsort(abs(kept@w))[:3]],np.zeros((3,14))])
    base = .01*np.eye(120)
    base[:106,:106] = h
    target,_,_ = fit(dst,np.r_[w,np.zeros(14)],base,c)
    m = Field()
    for stage in ('earlier','legacy'):
        if stage=='legacy':
            m.transition('passive')
        for game in paths[stage]:
            for t,e in zip(AT,game['events'],strict=True):
                if e['buy']:
                    x = observation(game['history'][:t],e['choices'])
                    m.learn(x[game['task']-1,:,:50],e['ranks'])
    return {'main':(.5*(w+target[:106]),target),'legacy':(m.w,m.w)}


def main() -> None:
    raw = json.loads((BASE/'pier_engine_games.json').read_text())
    scores = BASE/'pier_engine.json'
    score = json.loads(scores.read_text())
    users,_,draws = draw(np.array(score['orders']))
    panels = [r for i in range(280) for r in raw['tests'][str(i)]]
    xs = np.stack([observation(r['history'],r['choices']) for r in panels])
    labels = np.sign(np.array([e['ranks'][1:] for e in panels])@M.T)
    assert np.all(labels!=0.)
    conflict = labels[:,0]!=labels[:,1]
    results = {'main':[],'legacy':[]}
    for i,seed in enumerate(score['seeds']):
        actual = raw['streams'][str(seed)]
        s,t = [task-1 for task in actual['order']]
        for arm,(a,b) in final(actual['paths']).items():
            old = xs[:,s,:,:len(a)]@a
            now = xs[:,t,:,:len(a)]@b[:len(a)]
            if arm=='main':
                now += 2.*(xs[:,t,:,:14]-xs[:,s,:,:14])@b[106:]
            both = (np.sign(old@M.T)==labels[:,s])&(np.sign(now@M.T)==labels[:,t])
            for k,mask in [('joint',conflict),('agreement',~conflict)]:
                assert abs(both[mask].mean()-score['trials'][arm][i][k])<1.e-12
            results[arm].append(draws@both.reshape(280,-1).mean(1)/280.)
    rates = {k:(users*np.stack(v,1)).sum(1) for k,v in results.items()}
    rates['difference'] = rates['main']-rates['legacy']
    report = dict(code=digest(Path(__file__)),score=digest(scores),
                  estimates={k:interval(v) for k,v in rates.items()})
    save(OUT,report)
    print(report)


if __name__=='__main__':
    main()
