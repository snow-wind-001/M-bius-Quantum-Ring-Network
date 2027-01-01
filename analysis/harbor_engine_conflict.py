"""Post-hoc diagnosis. Keep target and actual requests fixed; substitute source snapshot at recall."""
from __future__ import annotations

import json

import numpy as np

from analysis.harbor_engine_check import BASE, L, R, digest, observation, refit
from experiments.arc_engine_score import interval
from experiments.harbor_engine_score import draw
from experiments.reef_engine_dev import save

OUT = BASE/'harbor_engine_conflict.json'


def main() -> None:
    raw = json.loads((BASE/'harbor_engine_games.json').read_text())
    result = json.loads((BASE/'harbor_engine.json').read_text())
    orders = np.array(result['orders'])
    users,_,samples = draw(orders)
    tests = [row for i in range(280) for row in raw['tests'][str(i)]]
    source = np.array([observation(r['history'],r['choices']) for r in tests])
    ranks = np.array([r['ranks'][1:] for r in tests])
    y = ranks[:,:,R]>ranks[:,:,L]
    assert np.all(ranks[:,:,R]!=ranks[:,:,L])
    conflict = y[:,0]!=y[:,1]

    def aggregate(mask, ok):
        count = lambda v:samples@v.sum(1).reshape(280,3).sum(1)
        return count(mask&ok)/count(mask)

    metrics = {}
    for i,seed in enumerate(result['seeds']):
        stream = raw['streams'][str(seed)]
        s,_,t = stream['order']
        weights,_,_ = refit(stream['paths'])
        v = source@weights[[0,-1]].T
        decisions = v[:,:,R,:]>v[:,:,L,:]
        assert np.all(v[:,:,R,:]!=v[:,:,L,:])
        old,now = decisions[:,s-1,:,0],decisions[:,s-1,:,1]
        frozen,new = decisions[:,t-1,:,0],decisions[:,t-1,:,1]
        target_ok = new==y[:,t-1]
        pre = frozen==y[:,t-1]
        initial = old==y[:,s-1]
        final = now==y[:,s-1]
        data = {}
        for label,mask in [('opposite',conflict),('agree',~conflict)]:
            for key,z in [('new',target_ok),('source',initial),('old',final),('pre',pre),
                          ('joint',target_ok&final),('keep',target_ok&initial),
                          ('reversed',new!=now),('source_flip',old!=now),
                          ('lost',initial&~final),('gained',~initial&final),
                          ('both_wrong',~target_ok&~final)]:
                data[label+'_'+key] = aggregate(mask,z)
            data[label+'_gain'] = data[label+'_new']-data[label+'_pre']
            data[label+'_restore'] = data[label+'_keep']-data[label+'_joint']
            data[label+'_drift'] = data[label+'_old']-data[label+'_source']
        np.testing.assert_allclose(data['opposite_joint'][0],result['trials']['active'][i]['joint'])
        for k,v in data.items():
            metrics.setdefault(k,[]).append(v)
    estim = {k:interval((users*np.stack(vals,1)).sum(1)) for k,vals in metrics.items()}
    save(OUT,dict(code=digest(BASE.parent/'harbor_engine_conflict.py'),
                  score=digest(BASE/'harbor_engine.json'),estimates=estim))
    for k,v in estim.items():
        print(k,(100*np.array(v)).round(3).tolist())


if __name__=='__main__':
    main()
