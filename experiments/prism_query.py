"""Live counterfactual teaching with single-bit purchases and an independent realized action."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import prism_confirm as b, loom_study as a
from mqr.studies.loom_filter import OrthogonalDelay
from mqr.studies.prism_query import choose, redirect
from mqr.studies.prism_threshold import Guarded
from mqr.studies.prism_model import Evidence

SEEDS = tuple(range(33301,33333))
WORLDS = ('break','stable')
MODES = ('active','guarded','basepick','coldpick','reset','share','eager','instrument')
PICK = ('active','basepick','coldpick','eager','instrument')
FILE = a.OUT/'prism_query.npz'
LEFT,RIGHT = np.array(list(combinations(range(8),2))).T
MAX_QUESTIONS = 12


def lock() -> dict:
    return {**b.lock(),**b.base.inputs(__file__,'analysis/prism_query_plan.md','mqr/studies/prism_query.py')}


def student(channels, mode: str):
    if mode in ('eager','coldpick'):
        return Evidence(channels,'neutral' if mode=='eager' else 'cold')
    if mode in PICK:
        return Guarded(channels,'public10' if mode=='instrument' else 'guarded')
    return b.learner(channels,mode)


def options(board, actual: list, history: list, seed: int, white: np.ndarray) -> tuple:
    """The first two of eight are the operative options. No hidden answer influences the menu."""
    points = actual + [v for v in a.menu(board,random.Random(seed),8) if v not in actual][:6]
    assert len(set(points))==8
    vec = np.zeros((8,12))
    for i in range(1,8):
        vec[i] = a.raw(board,[points[0],points[i]],history)
    return points,(vec[RIGHT]-vec[LEFT]) @ white


def lesson(seed: int, j: int, task: tuple, s, mode: str, out: dict, times: np.ndarray) -> None:
    key, truth, review = task
    opened = s.listen(key)
    assert opened != review
    states = [s.w.copy()]
    out['gate'][j,0] = s.weight
    for g in range(2):
        game = seed*1000+2*j+g
        rng = random.Random(game)
        board = a.prefix(rng)
        ring = OrthogonalDelay()
        for point in board.move_history:
            ring.push(point)
        for t in range(16):
            actual = a.menu(board,rng,2)
            start = perf_counter()
            past = ring.query(a.LAGS)
            x = a.raw(board,actual,past) @ a.WHITE
            choice,ask,_ = s.propose(key,x)
            query = actual
            q = x
            replaced = False
            if ask and mode in PICK and len(states)<=MAX_QUESTIONS:
                pts, contrasts = options(board,actual,past,game*100+t,a.WHITE)
                best = choose(s,contrasts,cold=mode in ('coldpick','basepick'))
                q = contrasts[best]
                query = [pts[LEFT[best]],pts[RIGHT[best]]]
                redirect(s,q)
                replaced = True
            times[0] += perf_counter()-start
            board.play(actual[choice])
            reply = a.menu(board,rng,1)[0]
            board.play(reply)
            ring.push(actual[choice])
            ring.push(reply)
            # Exactly one binary label. Realized correctness is scored only for the evaluation file.
            label = int(q@truth>0.) if ask else -1
            before = perf_counter()
            if ask:
                step = s.settle(bool(label) if replaced else label==choice)
                states.append(s.w.copy())
            else:
                step = s.settle(None)
            times[1] += perf_counter()-before
            out['moves'][j,g,t] = [*actual,choice,reply,int(ask),int((x@truth>0.)==choice)]
            if ask:
                out['request'][j,g,t] = [*query,label]
            out['turns'][j,16*g+t] = round(step,7)
        board.play(100)
        board.play(100)
        assert board.game_over
    out['gate'][j,1] = s.weight
    out['w'][j] = s.w
    out['curve'][j,:len(states)] = ((a.EXAM @ np.stack(states).T>0.)==
                                      (a.EXAM @ truth>0.)[:,None]).sum(0)


def run(seed: int) -> dict:
    data = {}
    for world in WORLDS:
        tasks = b.schedule(seed,world)
        for mode in MODES:
            start = perf_counter()
            s = student(a.FEATURE['semantic'],mode)
            time = np.zeros(3)
            out = dict(curve=np.full((42,33),-1,np.int16),moves=np.empty((42,2,16,6),np.uint8),
                       request=np.full((42,2,16,3),-1,np.int8),turns=np.zeros((42,32)),
                       gate=np.empty((42,2)),w=np.empty((42,12)))
            seen = {}
            for j,task in enumerate(tasks):
                lesson(seed,j,task,s,mode,out,time)
                key,_,old = task
                if old:
                    np.testing.assert_array_equal(s.w,seen[key])
                else:
                    seen[key] = s.w.copy()
                assert all(np.array_equal(s.saved[k],z) for k,z in seen.items() if k!=key)
            assert s.paid==out['moves'][:,:,:,4].sum()==(out['request'][:,:,:,2]>=0).sum()
            time[2] = perf_counter()-start
            out.update(elapsed=time)
            data.update({world+'_'+mode+'_'+k:v for k,v in out.items()})
    return data


def main() -> None:
    tic = perf_counter()
    matrix,_ = a.build()
    args = dict(semantic=b.lang.load()),matrix,a.panel(330023,1024)@matrix
    rows = []
    with ProcessPoolExecutor(max_workers=4, initializer=a.init, initargs=args) as pool:
        for i,row in enumerate(pool.map(run,SEEDS)):
            rows.append(row)
            if i%4==3:
                print('C',i+1,round(perf_counter()-tic,2),flush=True)
    arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays.update(inputs=json.dumps(lock(),sort_keys=True),seeds=SEEDS,modes=MODES,worlds=WORLDS,exam=330023)
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as data:
            assert set(arrays)==set(data)
            for k,v in arrays.items():
                if not k.endswith('_elapsed'):
                    np.testing.assert_array_equal(data[k],v)
    else:
        with FILE.open('xb') as f:
            np.savez_compressed(f,**arrays)


if __name__=='__main__':
    main()
