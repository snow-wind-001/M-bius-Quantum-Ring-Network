"""Confirm a cold-information constraint on independent students under two unannounced changes."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random
from time import perf_counter

import numpy as np

from experiments import loom_study as a, prism_query as c
from mqr.studies.prism_floor import protected_question
from mqr.studies.prism_threshold import Guarded
from mqr.studies.tidal_words import OUT

FILE = OUT/'prism_floor.npz'
SEEDS = tuple(range(33401,33465))
ARMS = ('floor','active','coldpick','eager','share')


def lock() -> dict:
    return {**c.lock(),**c.b.base.inputs(__file__,'analysis/prism_floor_plan.md','mqr/studies/prism_floor.py')}


def floor_lesson(seed, j, task, s, _, out, times) -> None:
    key, truth, review = task
    fresh = s.listen(key)
    assert fresh != review
    states = [s.w.copy()]
    out['gate'][j,0] = s.weight
    for g in range(2):
        game = seed*1000+2*j+g
        rng = random.Random(game)
        b = a.prefix(rng)
        ring = a.OrthogonalDelay()
        for p in b.move_history:
            ring.push(p)
        for t in range(16):
            actual = a.menu(b,rng,2)
            start = perf_counter()
            past = ring.query(a.LAGS)
            x = a.raw(b,actual,past) @ a.WHITE
            choice,buy,_ = s.propose(key,x)
            query,y = actual,x
            design = buy and s.n<c.MAX_QUESTIONS
            if design:
                pts,deltas = c.options(b,actual,past,game*100+t,a.WHITE)
                selected,free,fraction = protected_question(s,deltas)
                out['floor'][j,g,t] = selected,free,fraction
                query = [pts[c.LEFT[selected]],pts[c.RIGHT[selected]]]
                y = deltas[selected]
                c.redirect(s,y)
            times[0] += perf_counter()-start
            b.play(actual[choice])
            reply = a.menu(b,rng,1)[0]
            b.play(reply)
            ring.push(actual[choice])
            ring.push(reply)
            label = int(y@truth>0.) if buy else -1
            start = perf_counter()
            if buy:
                step = s.settle(bool(label) if design else label==choice)
                states.append(s.w.copy())
                out['request'][j,g,t] = [*query,label]
            else:
                step = s.settle(None)
            times[1] += perf_counter()-start
            out['moves'][j,g,t] = [*actual,choice,reply,int(buy),int((x@truth>0.)==choice)]
            out['turns'][j,16*g+t] = round(step,7)
        b.play(100)
        b.play(100)
        assert b.game_over
    out['gate'][j,1] = s.weight
    out['w'][j] = s.w
    out['curve'][j,:len(states)] = ((a.EXAM@np.stack(states).T>0.)==(a.EXAM@truth>0.)[:,None]).sum(0)


def run(seed: int) -> dict:
    tasks = c.b.schedule(seed,'break')
    record = {}
    for mode in ARMS:
        tic = perf_counter()
        s = Guarded(a.FEATURE['semantic']) if mode=='floor' else c.student(a.FEATURE['semantic'],mode)
        out = dict(moves=np.empty((42,2,16,6),np.uint8),request=np.full((42,2,16,3),-1,np.int8),
                   w=np.empty((42,12)),curve=np.full((42,33),-1,np.int16),turns=np.zeros((42,32)),
                   gate=np.zeros((42,2)),elapsed=np.zeros(3))
        if mode=='floor':
            out['floor'] = np.full((42,2,16,3),-1.)
        seen = {}
        lesson = floor_lesson if mode=='floor' else c.lesson
        for j,task in enumerate(tasks):
            lesson(seed,j,task,s,mode,out,out['elapsed'])
            key,_,old = task
            if old:
                np.testing.assert_array_equal(s.w,seen[key])
            else:
                seen[key] = s.w.copy()
            assert all(np.array_equal(s.saved[k],w) for k,w in seen.items() if k!=key)
        assert s.paid==out['moves'][:,:,:,4].sum()==(out['request'][:,:,:,2]>=0).sum()
        out['elapsed'][2] = perf_counter()-tic
        record.update({'break_'+mode+'_'+k:v for k,v in out.items()})
    return record


def main() -> None:
    start = perf_counter()
    W,_ = a.build()
    args = dict(semantic=c.b.lang.load()),W,a.panel(330024,1024)@W
    rows = []
    with ProcessPoolExecutor(max_workers=4,initializer=a.init,initargs=args) as workers:
        for j,row in enumerate(workers.map(run,SEEDS)):
            rows.append(row)
            if j%8==7:
                print(j+1,round(perf_counter()-start,2),flush=True)
    arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays.update(seeds=SEEDS, modes=ARMS, worlds=('break',), inputs=json.dumps(lock(),sort_keys=True),
                  exam=330024)
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as old:
            assert set(old)==set(arrays)
            for k,v in arrays.items():
                if not k.endswith('_elapsed'):
                    np.testing.assert_array_equal(old[k],v)
    else:
        with FILE.open('xb') as f:
            np.savez_compressed(f,**arrays)


if __name__=='__main__':
    main()
