"""E38D. Rejected-course private reading, checked on the original blind panel and new calls."""
from __future__ import annotations

from copy import deepcopy
import json

import numpy as np

from analysis import estuary38_switch_score as study
from analysis.estuary38_stats import _interval
from experiments import estuary38_cache as cache

OUT = study.b.env.DATA/'estuary38_cache.json'


def main() -> None:
    b = study.b
    lock = b.inputs()
    exam = study.ref.make_exam()
    lang = b.env.lang.load()
    arms = {m:[] for m in b.ARMS}
    live = json.loads(cache.OUT.read_bytes())
    assert live['inputs']==cache.inputs()
    counts = []
    restored,unused,added = 0,0,[]
    for seed in b.judge.SEEDS:
        data = b.run.load(seed,lock,b.DIR)
        tasks = b.schedule(seed)
        actual = live['rows'][str(seed)]
        proposed = deepcopy(data['council'])
        denied = [k for k,row in enumerate(proposed['events']) if row['decision']['choice']=='freeze']
        assert actual['failed']==[i+6 for i in denied]
        added.append(actual['bytes'])
        for j in denied:
            row = proposed['events'][j]
            chosen = row['proposed']
            unused += int(row['paid']==0)
            row['path'][-1] = chosen
            for later in proposed['events'][j:]:
                later['recall'][6+j] = chosen
            restored += 1
        data['council'] = proposed
        for m in b.ARMS:
            arms[m].append(study.examine(tasks,data[m],exam,lang))
        first,new,asked = 0,0,0
        for g in actual['games']:
            board = b.env.GoBoard(10)
            for i,p in enumerate(g['history']):
                if 8<=i<=48 and i%4==0:
                    assert board.position_key() not in exam[-1]
                board.play(p)
            assert board.game_over and g['history'][-2:]==[100,100] and g['review']
            for r in g['events']:
                assert not r['buy'] and r['ij']==[0,1] and r['bit'] in (0,1)
                first += int((r['points'][1]<r['points'][0])==r['bit'])
                new += int(r['act']==r['bit'])
                asked += 1
        counts.append([first,new,asked])
    scores = study.metrics(arms)
    a = np.asarray(counts)
    a = a[a[:,2]>0]
    n = len(a)
    rng = np.random.default_rng(384011)
    draws = np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1./n),10000)])
    contrast = (draws @ (a[:,1]-a[:,0]))/(draws @ a[:,2])
    scores['audit'] = dict(students=n,restored=restored,unpaid=unused,counts=counts,
                           sums=a.sum(0).tolist(),difference=_interval(contrast),bytes=added)
    scores['games'] = study.ref.digest(cache.OUT)
    if OUT.exists():
        assert scores==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(scores,f,indent=1,allow_nan=False)
    print(scores['audit'],scores['estimate']['council'],scores['gates'])


if __name__=='__main__':
    main()
