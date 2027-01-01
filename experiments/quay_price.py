"""E34C. One continuing policy per arm, plus fresh per-course matched controls."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import quay_stream as b
from experiments import quay_trial as q
from mqr.studies.quay_memory import text_key
from mqr.studies.quay_price import METHODS, Priced

SEEDS = tuple(range(34301,34333))
FILE = q.OUT/'quay_price.npz'
META = FILE.with_suffix('.json')
EXAM = 340023


def lock() -> dict:
    paths = [Path(__file__),q.ROOT/'analysis/quay_price_plan.md',q.ROOT/'analysis/quay_price_detail.md',
             q.ROOT/'mqr/studies/quay_price.py']
    return {**b.lock(),**{str(p.relative_to(q.ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}}


def trace(s: Priced, game: int, teacher: np.ndarray, time: np.ndarray) -> tuple:
    states = [s.w.copy()]
    parts = [q.episode(s,game+g,teacher,states,time) for g in range(2)]
    moves,steps = (np.concatenate([row[k] for row in parts]) for k in range(2))
    target = q.a.EXAM @ teacher>0.
    curve = np.full(33,-1,'i2')
    curve[:len(states)] = ((q.a.EXAM @ np.stack(states).T>0.)==target[:,None]).sum(0)
    return moves,steps,curve,target


def play(seed: int, lessons: list, method: str) -> dict:
    channels,scores = q.a.FEATURE
    s = Priced(channels,{},method)
    moves = np.empty((42,32,9),'i2')
    fields = np.zeros((36,len(q.FIELDS)))
    history = np.zeros((36,36,2),'u2')
    curves = np.empty((36,33),'i2')
    alt_moves = np.empty((36,32,9),'i2')
    alt_scores = np.empty((36,33),'i2')
    alt_text = np.zeros(36,int)
    addr,keys,truth = {},[],[]
    elapsed = np.zeros(3)
    alt_time = np.zeros(3)
    tic = perf_counter()
    for j,(key,w,old,alt,_) in enumerate(lessons):
        s.addresses[key] = text_key(scores[key[0]],scores[key[1]])
        assert s.listen(key)!=old
        if method=='value' and not old:
            before = perf_counter()
            control = deepcopy(s)
            alt_time[2] += perf_counter()-before
        game = seed*1000+2*j
        actual,steps,curve,gold = trace(s,game,w,elapsed)
        moves[j] = actual
        buy = actual[:,4]>0
        if old:
            assert not buy.any()
            s.seal()
            continue
        mass = s.belief.mass
        assert s.belief.n==buy.sum()
        decided = s.w.copy()
        s.seal()
        i = len(truth)
        truth.append(gold)
        curves[i] = curve
        keys.extend([key,*alt])
        for p in [key,*alt]:
            addr[p] = text_key(scores[p[0]],scores[p[1]])
        decoded = s.memory.read(keys,addr)
        np.testing.assert_allclose(decoded[-5],decided,atol=1.e-13,rtol=0.)
        ok = (decoded @ q.a.EXAM.T>0.).reshape(-1,5,1024)==np.stack(truth)[:,None]
        history[i,:i+1,0] = ok[:,0].sum(1)
        history[i,:i+1,1] = ok[:,1:].sum((1,2))
        fields[i] = (buy.sum(),actual[:,5].sum(),steps.sum(),(steps[buy]==0.).sum(),s.memory.nbytes,
                     1,0,0,*mass,(buy&(actual[:,:2]!=actual[:,6:8]).any(1)).sum())
        if method=='value':
            before = perf_counter()
            start = 32 if buy.sum()<12 else int(np.flatnonzero(buy)[11])+1
            control.sample = set(random.Random(34300000+game).sample(
                range(start,32),max(0,int(buy.sum())-12)))
            other,_,cc,_ = trace(control,game,w,alt_time)
            assert np.array_equal(actual[:start],other[:start])
            assert buy.sum()==other[:,4].sum()
            alt_moves[i],alt_scores[i] = other,cc
            control.seal()
            alt_text[i] = ((control.memory.read(alt,addr)@q.a.EXAM.T>0.)==gold[None]).sum()
            alt_time[2] += perf_counter()-before
    assert s.paid==moves[...,4].sum() and s.memory.nbytes==324
    elapsed[2] = perf_counter()-tic-alt_time[2]
    out = dict(moves=moves,rows=fields,curves=curves,scores=history,elapsed=elapsed,
               decisions=np.array([s.considered,s.rejected]))
    if method=='value':
        out.update(alt_moves=alt_moves,alt_curves=alt_scores,alt_text=alt_text,alt_elapsed=alt_time)
    return out


def one(seed: int) -> dict:
    lessons = b.tasks(seed,'mixed')
    out = dict(block=np.array([item[4] for item in lessons if not item[2]],'i1'))
    for name in METHODS:
        out.update({name+'_'+k:v for k,v in play(seed,lessons,name).items()})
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
                  methods=METHODS,fields=q.FIELDS,exam=EXAM)
    text = json.dumps(config,indent=2)
    if META.exists():
        assert text==META.read_text()
    else:
        META.write_text(text)


if __name__=='__main__':
    main()
