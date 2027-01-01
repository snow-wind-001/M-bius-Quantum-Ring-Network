"""Post hoc endpoint intervention under the same paid boards and local readout targets."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from analysis.prism_guard import intervals
from analysis.prism_guard_verify import CHECK, load
from experiments.prism_guard import (
    ARMS, DATA, SEEDS, WORLDS, a, environment, masks, objects,
)
from mqr.studies.prism_guard import Guarded, Readout

NAMES = ('soft24','free24','soft36','free36','nearest24','nearest36')
PLAN = Path(__file__).with_name('prism_guard_locked_plan.md')
OUT = DATA.with_name('prism_guard_locked.json')


def endpoints(seed: int, world: str, log: np.ndarray) -> np.ndarray:
    stores = [Readout(ARMS[k],a.FEATURE) for k in NAMES]
    factual = Guarded(ARMS['soft24'],a.FEATURE)
    keys, labels = [], []
    scores = np.zeros((len(stores),36,36,2),dtype='u2')
    for j,(key,w,old,alt) in enumerate(environment(seed,world)):
        assert factual.listen(key) != old
        states = []
        games = [a.one_game(random.Random(seed*1000+2*j+i),factual,key,w,set(),16*i,states,
                            [0.,0.]) for i in range(2)]
        assert np.array_equal(masks(games),log[j])
        if old:
            continue
        keys.extend([key,*alt])
        labels.append(a.EXAM @ w > 0)
        target = states[-1]
        index = len(labels)-1
        for m,store in enumerate(stores):
            assert store.prepare(key)
            store.publish(target)
            store.close()
            np.testing.assert_allclose(store.read([key])[0],target,atol=1.e-10,rtol=0)
            if m==0:
                np.testing.assert_allclose(store.W,factual.memory.W,atol=1.e-10,rtol=0)
            pred = (store.read(keys)@a.EXAM.T > 0).reshape(-1,5,1024)
            ok = pred == np.stack(labels)[:,None]
            scores[m,index,:index+1,0] = ok[:,0].sum(-1)
            scores[m,index,:index+1,1] = ok[:,1:].sum((1,2))
    return scores


def worker(row: tuple) -> list:
    s,mask = row
    return [endpoints(s,world,mask[i]) for i,world in enumerate(WORLDS)]


def main() -> None:
    data = load()
    ix = list(ARMS).index('soft24')
    jobs = list(zip(SEEDS,data['mask'][:,:,ix],strict=True))
    with ProcessPoolExecutor(max_workers=3,initializer=a.init,initargs=objects()) as pool:
        scores = np.array(list(pool.map(worker,jobs)))
    assert np.array_equal(scores[:,:,0],data['scores'][:,:,ix])
    start = np.arange(36)
    mask = start[:,None]>=start
    sample = np.random.default_rng(331944).integers(32,size=(10000,32))
    weight = np.stack([np.bincount(row,minlength=32) for row in sample])/32
    out = dict(sources={p.name:sha256(p.read_bytes()).hexdigest()
                        for p in (PLAN,Path(__file__),CHECK)})
    for wi,world in enumerate(WORLDS):
        groups, paired = {}, {}
        for m,name in enumerate(NAMES):
            s = scores[:,wi,m]/np.array([1024,4096])
            initial = s[:,start,start,:][:,:-1]
            old = s[:,-1,:-1].mean(1)
            drop = (initial-np.where(mask[None,:,:,None],s,1.).min(1)[:,:-1]).mean(1)
            groups[name] = dict(original=old[:,0],reword=old[:,1],drop=drop[:,0],alt_drop=drop[:,1])
        for width in ('24','36'):
            for alt in ('free','nearest'):
                left,right = 'soft'+width, alt+width
                paired[left+'-'+right] = intervals(
                    {k:v-groups[right][k] for k,v in groups[left].items()},weight)
        out[world] = dict(paired=paired, means={k:{a:float(x.mean()) for a,x in v.items()}
                                               for k,v in groups.items()})
        print(world,paired['soft24-free24'])
    if OUT.exists():
        assert json.loads(OUT.read_bytes()) == out
    else:
        with OUT.open('x') as f:
            json.dump(out,f,indent=2)


if __name__ == '__main__':
    main()
