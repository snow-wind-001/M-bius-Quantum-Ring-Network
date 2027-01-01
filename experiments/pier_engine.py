"""E35. Fresh paired, closed-loop Sayuri decisions under equal and half budgets."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter

import numpy as np

from experiments import harbor_engine as old
from experiments.dune_engine import (
    AT, DATA, ROOT, SayuriGTPClient, beginning, digest, discover_sayuri_paths, menu, require,
)
from mqr.studies.harbor_engine import Field, proposal
from mqr.studies.pier_engine import LIVE, Pupil, design, inputs

PLAN = ROOT/'analysis/pier_engine_plan.md'
LOCK = 'dc1fbd035c0f732c86a07fd924e64827c87b567ca9abf72ea114ad195fd60de9'
OUT = DATA/'pier_engine_games.json'
SEEDS = tuple(range(36501,36517))
N = 280
SOURCE = ('common','earlier')
TASKS = ('unused','point','neighbor')


def manifest() -> dict:
    require(digest(PLAN)==LOCK,'plan')
    files = [PLAN,old.OUT,ROOT/'analysis/pier_engine_dev.py',
             ROOT/'mqr/studies/pier_engine.py',ROOT/'experiments/pier_engine.py']
    return {**old.inputs(), **{str(f.relative_to(ROOT)):digest(f) for f in files}}


def start(mode: str, earlier: Field | None = None, common: Pupil | None = None):
    if mode=='earlier':
        return Field()
    if mode=='common':
        return Pupil()
    if mode=='legacy':
        model = deepcopy(earlier)
        model.transition('passive')
    else:
        model = deepcopy(common)
        model.mode = mode
        model.transition()
    return model


def inference(model, views: np.ndarray, task: int, recall: bool) -> tuple:
    if isinstance(model,Field):
        return design(views,task,50),model.w
    return model.rows(views,task,recall),model.weights(recall)


def game(seed: int, j: int, mode: str, model, engine, cache: dict | None) -> dict:
    task,domain,review = old.teacher.lesson(seed,j,old.order(seed))
    b,delay = beginning(11100000+seed,j,None)
    r = random.Random(1114000000+100*seed+j)
    visits = np.zeros(100,int)
    events = []
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            points = menu(b,random.Random(1122000000+1000*seed+10*j+k),16)
            views = inputs(b,delay,points)
            x,w = inference(model,views,task,j==21)
            pick,margin = proposal(x,w,points)
            original = b.copy()
            b.play(points[pick])
            delay.push(points[pick])
            buy = old.paid(j,k,mode)
            ranks = None
            if buy or review:
                ranks = (cache['events'][k]['ranks'] if cache else
                         old.teacher.receipt(engine,original,points,task))
            step = model.learn(x,ranks) if buy else 0.
            events.append(dict(choices=points,pick=pick,margin=margin,buy=buy,ranks=ranks,step=step))
        else:
            point = old.teacher.old.filler(b,domain,r,visits)
            b.play(point)
            if point<100:
                delay.push(point)
        require(len(b.move_history)<425,'length')
    require(b.move_history[-2:]==[100,100] and len(events)==8,'terminal')
    return dict(j=j,domain=domain,review=review,task=task,events=events,history=b.move_history,
                score=b.score()['margin_black'])


def session(seed: int, engine, previous: dict | None) -> dict:
    common,earlier = None,None
    paths = {}
    for mode in (*SOURCE,*LIVE):
        model = start(mode,earlier,common)
        first,last = (0,7) if mode in SOURCE else (14,22)
        paths[mode] = []
        for j in range(first,last):
            cache = previous['paths'][mode][j-first] if previous else None
            paths[mode].append(game(seed,j,mode,model,engine,cache))
        if mode=='common':
            common = model
        if mode=='earlier':
            earlier = model
    return dict(order=[old.order(seed)[i] for i in (0,2)],paths=paths)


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
            tests[str(i)] = [old.teacher.panel(35000+i,d,e,cache['tests'][str(i)][d] if cache else None)
                             for d in range(3)]
    return streams,tests


def main(replay: bool = False) -> None:
    require(OUT.exists()==replay,'existing archive needs --replay')
    hashes = manifest()
    engine = [digest(p) for p in discover_sayuri_paths()]
    require(engine==json.loads(old.OUT.read_text())['engine'],'teacher')
    clock = perf_counter()
    streams,tests = {},{}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block,part in pool.map(worker,[(rank,replay) for rank in range(2)]):
            streams.update(block)
            tests.update(part)
    require(len(streams)==16 and len(tests)==N and manifest()==hashes,'cohort')
    raw = dict(inputs=hashes,engine=engine,streams=streams,tests=tests)
    if replay:
        saved = json.loads(OUT.read_text())
        saved.pop('seconds')
        require(saved==raw,'replay')
    else:
        raw['seconds'] = perf_counter()-clock
        with OUT.open('x') as f:
            f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
    print('verified',perf_counter()-clock)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true')
    main(parser.parse_args().replay)
