"""Teacher-only checks and paired contrasts for the C prior interventions."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.loom_ablate import ARMS, DATA, FIELDS, META, WORLDS, c, hashes
from mqr.studies.loom_ablate import by_block, perfect, scrambled


TARGET = DATA.with_name('loom_ablate_score.json')
BLOCKS = {'all':slice(None), 'early':slice(12), 'middle':slice(12,24), 'late':slice(24,36)}


def summarize(x: np.ndarray, weights: np.ndarray, arms: tuple = ARMS) -> dict:
    """[student,arm,lesson,field], with positive first/stable penalties for every miss."""
    assert x.dtype.kind == 'f' and x.shape[1] == len(arms)
    d = {name:x[...,i] for i,name in enumerate(FIELDS)}
    cols = dict(bill=d['fee'].sum(-1),fee=d['fee'].mean(-1),n=d['first'].mean(-1),
                stable=d['stable'].mean(-1), final=d['correct'].mean(-1)/1024,
                online=d['actions'].mean(-1)/32,fail=d['failed'].mean(-1),
                final_fail=d['final_fail'].mean(-1))
    result = {}
    for i,arm in enumerate(arms):
        means,changes = {},{}
        for key,v in cols.items():
            means[key] = float(v[:,i].mean())
            diff = v[:,0] - v[:,i]
            changes[key] = [float(diff.mean()),*np.percentile(weights@diff,[2.5,97.5]).tolist()]
        result[arm] = dict(means=means,share_minus=changes,
                           failed=int(d['failed'][:,i].sum()),missed_end=int(d['final_fail'][:,i].sum()))
    return result


def address_stats() -> dict:
    base = c.load()
    truth = perfect()
    mapping = np.stack([scrambled(base,seed) for seed in c.SEEDS])
    inv = {}
    for name,idx in zip(('board','time'), by_block()):
        before = base[idx]
        after = mapping[:,idx]
        pair = np.triu_indices(len(idx),1)
        same = (before[:,None] == before)[pair]
        groups = (after[:,:,None] == after[:,None,:])[:,pair[0],pair[1]]
        inv[name] = dict(actual=int((before == truth[idx]).sum()),
                         permuted=float(np.mean((after==truth[idx]).sum(1))),
                         min_pairs_changed=int(np.min((groups!=same).sum(1))))
    return inv


def main() -> None:
    info = json.loads(META.read_bytes())
    assert info['inputs']==hashes() and info['digest']==sha256(DATA.read_bytes()).hexdigest()
    with np.load(DATA,allow_pickle=False) as z:
        x, reviews = z['values'].astype(float),z['reviews'].astype(float)
    assert x.shape == (32,2,6,36,9)
    assert np.array_equal(x[:,:,0,:,7:],x[:,:,1,:,7:])
    assert np.array_equal(x[:,:,0,:,7:],x[:,:,3,:,7:])
    for k in (3,4):
        assert np.array_equal(x[:,:,0,:,0],x[:,:,k,:,0])
    draws = np.random.default_rng(320041).integers(32,size=(10000,32))
    weights = np.stack([np.bincount(row,minlength=32) for row in draws])/32
    output = dict(sources={p.name:sha256(p.read_bytes()).hexdigest()
                           for p in (META,Path(__file__),c.STATS)},mapping=address_stats())
    base = json.loads(c.STATS.read_bytes())
    for k,world in enumerate(WORLDS):
        output[world] = {kind:summarize(x[:,k,:,ix],weights) for kind,ix in BLOCKS.items()}
        for name in ('bill','n','stable','final','online'):
            expected = base[world]['share']['means'][name][0]
            assert abs(output[world]['all']['share']['means'][name]-expected)<1e-10
        output[world]['review'] = dict(zip(ARMS,(reviews[:,k].mean((0,2))/32).tolist()))
        for key,info in output[world]['all'].items():
            print(world,key,*(round(info['means'][s],5) for s in ('bill','n','stable','final','online')))
    if TARGET.exists():
        assert json.loads(TARGET.read_bytes()) == output
    else:
        with TARGET.open('x') as f:
            json.dump(output,f,separators=(',',':'),allow_nan=False)


if __name__ == '__main__':
    main()
