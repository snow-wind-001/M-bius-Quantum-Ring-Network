"""E34. Buy displaced-rank questions only after the chosen action has been played."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter

import numpy as np

from experiments import prism_engine as teacher
from experiments.dune_engine import (
    AT, DATA, ROOT, SayuriGTPClient, beginning, digest, discover_sayuri_paths, menu, require,
)
from mqr.studies.harbor_engine import COLD, Field, features, operator, proposal, select
from mqr.studies.loom_engine import Learner, extend
from mqr.studies.tidal_engine import public

PLAN = ROOT/'analysis/harbor_engine_plan.md'
LOCK = '57b0dfef324f213831c53108537da088ab1b4248b6a9b81ea7ae4bfbc466c6db'
OUT = DATA/'harbor_engine_games.json'
SEEDS = tuple(range(35401,35413))
ARMS = ('active','passive','cold','full')
N = 280


def inputs() -> dict:
    require(digest(PLAN)==LOCK,'changed plan')
    files = [PLAN,teacher.OUT,ROOT/'analysis/harbor_engine_dev.py',
             ROOT/'mqr/studies/harbor_engine.py',ROOT/'experiments/harbor_engine.py']
    return {**teacher.inputs(), **{str(f.relative_to(ROOT)):digest(f) for f in files}}


def order(seed: int) -> list:
    return [1,0,2] if seed%2 else [2,0,1]


def paid(j: int, k: int, mode: str) -> bool:
    return teacher.purchase(j,k) and (j<14 or mode=='full' or k>=4)


def game(seed: int, j: int, mode: str, field: Field, policy: Learner,
         source: np.ndarray | None, engine, old: dict | None) -> dict:
    tasks = order(seed)
    task,domain,review = teacher.lesson(seed,j,tasks)
    b,delay = beginning(10200000+seed,j,None)
    r = random.Random(1040000000+100*seed+j)
    visits = np.zeros(100,int)
    events = []
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            pool = menu(b,random.Random(1050000000+1000*seed+10*j+k),32)
            if task:
                raw = features(b,delay)[...,:len(field.w)]
                x = operator(raw,task)[pool]
                w = source if mode in COLD and j==21 else field.w
            else:
                x = extend(public(b,delay,pool[:2])[0][pool])
                w = policy.w
            pick,margin = proposal(x,w,pool)
            original = b.copy()
            b.play(pool[pick])
            delay.push(pool[pick])
            buy = paid(j,k,mode)
            ix = list(range(16))
            if mode=='active' and j>=14 and buy:
                ix = select(operator(raw,tasks[0])[pool]@source,x@field.w)
            ranks = None
            if buy or review:
                ranks = (old['events'][k]['ranks'] if old else
                         teacher.receipt(engine,original,[pool[a] for a in ix],task))
            step = (policy if task==0 else field).learn(x[ix],ranks) if buy else 0.
            events.append(dict(pool=pool,ix=ix,pick=pick,margin=margin,buy=buy,ranks=ranks,step=step))
        else:
            point = teacher.old.filler(b,domain,r,visits)
            b.play(point)
            if point<100:
                delay.push(point)
        require(len(b.move_history)<425,'length')
    require(b.move_history[-2:]==[100,100] and len(events)==8,'terminal')
    return dict(j=j,domain=domain,review=review,task=task,events=events,history=b.move_history,
                score=b.score()['margin_black'])


def session(seed: int, engine, previous: dict | None) -> dict:
    primary = Field()
    policy = Learner()
    policy.changed = True
    paths = {}
    for arm in ('common',*ARMS):
        first,last = (0,14) if arm=='common' else (14,23)
        field = primary if arm=='common' else deepcopy(primary)
        source = None
        if arm!='common':
            source = primary.w.copy()
            field.transition(arm)
        paths[arm] = []
        for j in range(first,last):
            cache = previous['paths'][arm][j-first] if previous else None
            paths[arm].append(game(seed,j,arm,field,policy,source,engine,cache))
    return dict(order=order(seed),paths=paths)


def worker(args: tuple) -> tuple:
    rank,replay = args
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(),board_size=10,threads=1,playouts=1))
    streams,tests = {},{}
    with ctx as e:
        for seed in SEEDS[rank::2]:
            k = str(seed)
            streams[k] = session(seed,e,cache['streams'][k] if cache else None)
            print('complete',seed,flush=True)
        for i in range(rank,N,2):
            tests[str(i)] = [teacher.panel(34020+i,d,e,cache['tests'][str(i)][d] if cache else None)
                             for d in range(3)]
    return streams,tests


def main(replay: bool = False) -> None:
    require(OUT.exists()==replay,'existing archive needs --replay')
    manifest = inputs()
    engine = [digest(p) for p in discover_sayuri_paths()]
    require(engine==json.loads(teacher.OUT.read_text())['engine'],'teacher')
    start = perf_counter()
    streams,tests = {},{}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block,part in pool.map(worker,[(rank,replay) for rank in range(2)]):
            streams.update(block)
            tests.update(part)
    require(len(streams)==12 and len(tests)==N and inputs()==manifest,'cohort')
    raw = dict(inputs=manifest,engine=engine,streams=streams,tests=tests)
    if replay:
        saved = json.loads(OUT.read_text())
        saved.pop('seconds')
        require(saved==raw,'replay')
    else:
        raw['seconds'] = perf_counter()-start
        with OUT.open('x') as f:
            f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
    print('verified',perf_counter()-start)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true')
    main(parser.parse_args().replay)
