"""Post-hoc E40C. Equalize input shapes, check fixed decisions by teacher margin."""
from __future__ import annotations

import json
import numpy as np
import torch

from analysis import inlet40_support_score as study
from analysis.estuary38_stats import _interval
from mqr.studies.inlet40_change import L,R

OUT = study.OUT.with_name('inlet40_margin.json')


def train(x: np.ndarray, y: np.ndarray) -> list:
    return [study.neural(x,y,s) for s in study.SEEDS]


def accuracy(h: np.ndarray, n: np.ndarray, boot: np.ndarray) -> list:
    return _interval((boot@h)/(boot@n))


def main() -> None:
    torch.set_num_threads(1)
    source = study.records
    previous = json.loads(study.OUT.read_bytes())
    x,y,seen = study.matrices(source.load(source.TRAIN))
    d = x['delta']
    fits = {k:train(x[k],y) for k in ('ends','wide')}
    # Same fan-in and seed but with the two extra views exact copies of the delta.
    fits['copies'] = train(np.tile(d,(1,1,1,3)),y)
    # Preserve the explicit delta and replace rich features by broad repeats of endpoints.
    def repeat(v):
        return np.tile(v,(1,1,1,8))[...,:174]
    fits['repeat'] = train(repeat(x['ends']),y)
    records = source.load(source.HOLD)
    test,truth,held = study.matrices(records)
    assert not seen.intersection(held)
    test['copies'] = np.tile(test['delta'],(1,1,1,3))
    test['repeat'] = repeat(test['ends'])
    fits['prior'] = study.PRIOR
    scores = study.predict(fits,test)
    margin = np.zeros_like(truth,dtype=float)
    for j,row in enumerate(records):
        raw = np.array(row['ownership'],np.int64)
        for k,(t,s) in enumerate(study.records.env.AXES):
            v = study.base.run.OPS[s,row['points']] @ (raw[0]-raw[t] if t else raw[0])
            margin[k,j] = np.abs(v[R]-v[L])/12.e6
    hits = {k:((v[:,:,R]-v[:,:,L]>1.e-12)==truth) for k,v in scores.items()}
    for k in ('prior','ends','wide'):
        np.testing.assert_array_equal(hits[k].reshape(9,120,-1).sum(-1),
                                      previous['fresh']['correct'][k])
    rng = np.random.default_rng(400811)
    boot = np.vstack([np.ones(120),rng.multinomial(120,np.full(120,1./120),2500)])
    results = {}
    for label,subset in [('level',slice(0,3)),('change',slice(3,9))]:
        a = margin[subset].transpose(1,0,2).reshape(120,-1)
        bins = dict(all=np.ones_like(a,bool),small=a<.05,medium=(a>=.05)&(a<.2),large=a>=.2)
        row = {}
        for band,mask in bins.items():
            n = mask.sum(1)
            h = {k:(v[subset].transpose(1,0,2).reshape(120,-1)&mask).sum(1)
                 for k,v in hits.items() if k in fits}
            row[band] = dict(n=int(n.sum()),fraction=float(mask.mean()),
                             scores={k:accuracy(t,n,boot) for k,t in h.items()},
                             ends_vs_copies=accuracy(h['ends']-h['copies'],n,boot),
                             wide_vs_repeat=accuracy(h['wide']-h['repeat'],n,boot))
        results[label] = row
        print(label,row['all'])
    if OUT.exists():
        assert json.loads(OUT.read_bytes())==results
    else:
        with OUT.open('x') as f:
            json.dump(results,f,indent=1,allow_nan=False)


if __name__=='__main__':
    main()
