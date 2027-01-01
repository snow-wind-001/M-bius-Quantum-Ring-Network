"""E34B. Pay for the chosen comparison, with regime probabilities learned between lessons."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import quay_trial as q
from mqr.studies.loom_filter import unit
from mqr.studies.quay_memory import text_key
from mqr.studies.quay_stream import Stream, MODES

SEEDS = tuple(range(34201,34233))
WORLDS = ('mixed','partial','both')
FILE = q.OUT/'quay_stream.npz'
META = FILE.with_suffix('.json')
EXAM = 340022


def lock() -> dict:
    paths = [Path(__file__),q.ROOT/'analysis/quay_stream_plan.md',q.ROOT/'mqr/studies/quay_stream.py']
    return {**q.lock(),**{str(p.relative_to(q.ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}}


def tasks(seed: int, world: str) -> list:
    if world!='mixed':
        return q.tasks(seed,world)
    rng = random.Random(342000+seed)
    days = np.full(36,-1,int)
    for start,idx in zip((5,15,25),rng.sample(range(3),3),strict=True):
        t = start+rng.randrange(3)
        days[t:t+rng.randint(4,5)] = idx
    lessons,seen = [],{}
    for (key,w,old,alt,_),(_,other,_) in zip(q.tasks(seed,'stable'),
                                               q.b.schedule(seed,'independent'),strict=True):
        if not old:
            block = int(days[len(seen)])
            if block==2:
                w = other
            elif block>=0:
                sl = slice(6*block,6*block+6)
                w = w.copy()
                w[sl] = other[sl]
                w = unit(w)
            seen[key] = w,block
        w,block = seen[key]
        lessons.append((key,w,old,alt,block))
    return lessons


def play(seed: int, lessons: list, mode: str) -> dict:
    tic = perf_counter()
    channels,scores = q.a.FEATURE
    s = Stream(channels,{},mode)
    trials = np.empty((42,32,9),'i2')
    panel = np.zeros((36,36,2),'u2')
    curve = np.full((36,33),-1,'i2')
    probs,rows,weights = [],[],[]
    time = np.zeros(3)
    truth,keys,addresses = [],[],{}
    for j,(key,w,old,alt,_) in enumerate(lessons):
        s.addresses[key] = text_key(scores[key[0]],scores[key[1]])
        assert s.listen(key)!=old
        estimates = [s.w.copy()]
        before = s.prior.copy()
        initial = None if old else s.pooled()
        games = [q.episode(s,seed*1000+2*j+k,w,estimates,time) for k in range(2)]
        steps = np.concatenate([v[1] for v in games])
        trials[j] = moves = np.concatenate([v[0] for v in games])
        buy = moves[:,4]>0
        if old:
            assert not buy.any()
            s.seal()
            np.testing.assert_array_equal(before,s.prior)
            continue
        n = len(rows)
        assert buy.sum()==s.belief.n==len(estimates)-1
        mass = s.belief.mass
        probs.append(np.stack([initial,s.pooled()]))
        s.seal()
        committed = s.memory.decoded()
        weights.append(estimates[-1])
        assert np.allclose(committed,np.stack(weights),atol=1.e-13,rtol=0.)
        rows.append((buy.sum(),moves[:,5].sum(),steps.sum(),(steps[buy]==0.).sum(),
                     s.memory.nbytes,1,0,0,*mass,(buy&(moves[:,:2]!=moves[:,6:8]).any(1)).sum()))
        truth.append(q.a.EXAM @ w>0.)
        curve[n,:len(estimates)] = ((q.a.EXAM@np.stack(estimates).T>0.)==truth[-1][:,None]).sum(0)
        keys.extend([key,*alt])
        for a,b in [key,*alt]:
            addresses[a,b] = text_key(scores[a],scores[b])
        # The evaluation service has a separate, never-trained text address book.
        pred = (s.memory.read(keys,addresses)@q.a.EXAM.T>0.).reshape(-1,5,1024)
        ok = pred==np.stack(truth)[:,None]
        panel[n,:n+1,0] = ok[:,0].sum(1)
        panel[n,:n+1,1] = ok[:,1:].sum((1,2))
    assert s.paid==trials[...,4].sum() and s.memory.nbytes==324
    time[2] = perf_counter()-tic
    return dict(scores=panel,moves=trials,curves=curve,rows=np.array(rows),elapsed=time,
                posterior=np.array(probs),final=np.array(weights))


def one(seed: int) -> dict:
    out = {}
    for world in WORLDS:
        stream = tasks(seed,world)
        out[world+'_block'] = np.array([v[4] for v in stream if not v[2]],'i1')
        for mode in MODES:
            data = play(seed,stream,mode)
            out.update({world+'_'+mode+'_'+k:v for k,v in data.items()})
    return out


def main() -> None:
    begin = perf_counter()
    hashes = lock()
    features,white,_ = q.load()
    args = features,white,q.a.panel(EXAM,1024)@white
    values = []
    with ProcessPoolExecutor(max_workers=3,initializer=q.a.init,initargs=args) as pool:
        for i,data in enumerate(pool.map(one,SEEDS)):
            values.append(data)
            if i%4==3:
                print(i+1,round(perf_counter()-begin,2),flush=True)
    results = {k:np.stack([d[k] for d in values]) for k in values[0]}
    assert hashes==lock()
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as z:
            assert set(z)==set(results)
            for k,v in results.items():
                if not k.endswith('_elapsed'):
                    np.testing.assert_array_equal(v,z[k],err_msg=k)
    else:
        with FILE.open('xb') as f:
            np.savez_compressed(f,**results)
    config = dict(inputs=hashes,hash=sha256(FILE.read_bytes()).hexdigest(),seeds=SEEDS,
                  modes=MODES,worlds=WORLDS,fields=q.FIELDS,exam=EXAM)
    text = json.dumps(config,indent=2)
    if META.exists():
        assert text==META.read_text()
    else:
        META.write_text(text)


if __name__=='__main__':
    main()
