"""New utterances. Interruption of the shared direction law is not announced to students."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import loom_study as a
from experiments.loom_shift_encode import load, META
from mqr.studies.loom_switch import Tracking,MODES
from mqr.studies.loom_words import BOARD,TIME,CARDS
from mqr.studies.loom_shift_words import SHIFT,NEW_BOARD,NEW_TIME
from mqr.studies.tidal_words import OUT,ROOT

FILE = OUT/'loom_switch.json'
STATS = OUT/'loom_switch_score.json'
SEEDS = tuple(range(32301,32333))
REMAP = {CARDS.index(old):SHIFT.index(new) for left,right in zip(BOARD+TIME,NEW_BOARD+NEW_TIME)
         for old,new in zip(left,right)}


def lock() -> dict:
    return {**a.lock(),**{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(),META,ROOT/'analysis/loom_switch_plan.md',ROOT/'mqr/studies/loom_bank.py',
        ROOT/'mqr/studies/loom_balance.py',ROOT/'mqr/studies/loom_switch.py')}}


def schedule(seed: int, world: str) -> list:
    normal, other = a.schedule(seed,'related'), a.schedule(seed,'unrelated')
    chosen = {}
    history = []
    for j,((key,w,old,ids),(p,v,again,_)) in enumerate(zip(normal,other,strict=True)):
        assert key==p and again==old
        if not old:
            chosen[key] = v if world=='interrupted' and 14<=j<28 else w
        history.append((tuple(REMAP[i] for i in key),chosen[key],old,ids))
    return history


def objects() -> tuple:
    W,_ = a.build()
    return dict(semantic=load()),W,a.panel(320023,1024)@W


def simulate(seed: int, world: str, mode: str, quota: list) -> dict:
    start = perf_counter()
    s = Tracking(a.FEATURE['semantic'],mode)
    snapshots, history = {},[]
    times = [0.,0.]
    for j,(key,w,review,_) in enumerate(schedule(seed,world)):
        fresh = s.listen(key)
        assert fresh != review
        sampled = set()
        if mode=='matched':
            sampled = set(random.Random(seed*100+j).sample(range(32),quota[j]))
        states = [s.w.copy()]
        before = s.weight
        games = [a.one_game(random.Random(seed*1000+2*j+i),s,key,w,sampled,i*16,states,times)
                 for i in range(2)]
        if review:
            assert np.array_equal(s.w,snapshots[key]) and len(states)==1
        else:
            snapshots[key] = s.w.copy()
        if mode=='matched':
            assert len(states)==1+quota[j]
        assert all(np.array_equal(v,s.saved[k]) for k,v in snapshots.items() if k!=key)
        teacher = a.EXAM @ w>0
        correct = ((a.EXAM@np.stack(states).T>0)==teacher[:,None]).sum(0)
        cut = int(((a.EXAM[:,:6]@s.w[:6]>0)==teacher).sum())
        history.append(dict(rounds=games,curve=correct.tolist(),cut=cut,w=s.w.tolist(),
                            gate=[before,s.weight],axes=len(s.axes)))
    assert s.paid==sum(len(t['curve'])-1 for t in history)
    return dict(lessons=history,seconds=[*times,perf_counter()-start],loss=s.loss.tolist(),
                optimal=s.optimal.tolist(),prior=s.transfer)


def batch(seed: int) -> dict:
    output = {}
    for world in ('related','interrupted'):
        groups, quota = {},[]
        for mode in MODES:
            row = simulate(seed,world,mode,quota)
            if mode=='share':
                quota = [len(t['curve'])-1 for t in row['lessons']]
            if mode=='queue':
                for x,y in zip(groups['share']['lessons'],row['lessons']):
                    assert x['rounds']==y['rounds'] and x['curve']==y['curve']
                    np.testing.assert_allclose(x['w'],y['w'],rtol=0,atol=1.e-9)
            groups[mode] = row
        output[world] = groups
    return output


def main() -> None:
    start = perf_counter()
    people = []
    with ProcessPoolExecutor(max_workers=3,initializer=a.init,initargs=objects()) as pool:
        for i,row in enumerate(pool.map(batch,SEEDS)):
            people.append(row)
            if i%4==3:
                print(i+1,round(perf_counter()-start,2))
    a.save(FILE,dict(inputs=lock(),people=people))


if __name__=='__main__':
    main()
