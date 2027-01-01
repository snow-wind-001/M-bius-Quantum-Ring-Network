"""Post hoc deadline check. A session that stopped earlier cannot receive more labels."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.tide43_intervals import interval, SEED

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results'
OUT = DATA/'tide43_budget.json'
LIMIT = 34560


def deadline(hits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and lasting success for integer hits [..., B+1]. Failure costs B+1."""
    passed = hits >= LIMIT
    limit = hits.shape[-1]
    times = np.arange(limit)
    return np.where(passed,times,limit).min(-1), np.where(passed,0,times+1).max(-1)


def summarize(arrays: dict, cap: int, users: np.ndarray, boards: np.ndarray) -> dict:
    """Sum costs across matched learners while resampling complete openings together."""
    paid = arrays['paid']
    assert paid.shape==(18,9) and paid.max()<=cap
    hit = arrays['hits']
    i,j = np.indices(paid.shape)
    last = hit[i,j,paid]
    assert np.array_equal(last,hit[:,:,-1])
    assert ((np.arange(17)[None,None,:,None] < paid[...,None,None]) |
            (hit==last[:,:,None,:])).all()
    old = arrays['old']
    np.testing.assert_array_equal(old[:,np.arange(9),np.arange(9)],last)
    blocks = []
    for start in range(0,len(users),64):
        w = users[start:start+64,:,None]
        def pool(x):
            counts = boards[start:start+64]@x.reshape(-1,120).T
            assert np.all(counts==np.rint(counts))
            return counts.astype(np.int64).reshape(len(w),18,9,-1)
        fresh = pool(hit[:,:,:cap+1])
        past = pool(old)
        first,stable = deadline(fresh)
        # Only the suffix at or after a given lesson is observable.
        keep = np.stack([past[:,:,k:,k].min(-1)>=LIMIT for k in range(9)],axis=-1)
        parts = dict(first=first,stable=stable,kept=keep,passed=fresh[...,-1]>=LIMIT)
        blocks.append({k:(v*w).sum(1) for k,v in parts.items()})
    return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def calculate() -> dict:
    """Use the same paired 2,500 draws as the formal scores. No policy is retrained."""
    rng = np.random.default_rng(SEED)
    def weights(n):
        return np.vstack([np.ones(n,np.int64),rng.multinomial(n,np.full(n,1./n),2500)])
    users,boards = weights(18),weights(120).astype(float)
    result = dict(seed=SEED,files={})
    groups = [('stream','',8,('bank','solo','vote')),
              ('switch','',8,('bank','latest','fixed','no_old','solo')),
              ('short','stable_',4,('bank','solo')),
              ('short','shift_',4,('bank','solo'))]
    for name,prefix,cap,models in groups:
        path = DATA/f'tide43_{name}.npz'
        digest = sha256(path.read_bytes()).hexdigest()
        assert digest==json.loads(path.with_suffix('.json').read_bytes())['arrays']
        result['files'][path.name] = digest
        data = {}
        with np.load(path,allow_pickle=False) as archive:
            for model in models:
                arrays = {k:archive[prefix+model+'_'+k] for k in ('paid','old','hits')}
                data[model] = summarize(arrays,cap,users,boards)
        scope = {'failure':cap+1}
        result[(name+'_'+prefix).rstrip('_')] = scope
        for stage,sl in [('all',slice(None)),('middle',slice(3,6)),('late',slice(6,None))]:
            scope[stage] = {}
            for model,rows in data.items():
                entry = {}
                for k,v in rows.items():
                    denom = 18*v[:,sl].shape[1]
                    entry[k] = interval(v[:,sl].sum(1),denom)
                    if k in ('passed','kept'):
                        entry[k+'_count'] = int(v[0,sl].sum())
                    delta = data['bank'][k]-v
                    entry['delta_'+k] = interval(delta[:,sl].sum(1),denom)
                scope[stage][model] = entry
    return result


if __name__=='__main__':
    obj = calculate()
    if OUT.exists():
        assert obj==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(obj,f,indent=1,allow_nan=False)
    for k in ('stream','switch','short_stable','short_shift'):
        print(k,[(m,r['passed_count'],r['kept_count'],r['delta_stable']) for m,r in obj[k]['all'].items()])
