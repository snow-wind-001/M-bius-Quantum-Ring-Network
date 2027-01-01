"""E32. Live post-move acquisitions, delayed independent audit games and no skipped labels."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import itertools
import json
import random
from time import perf_counter

import numpy as np

from experiments import arc_engine as old
from experiments.dune_engine import (
    AT, DATA, ROOT, TEXT, TEXTFILE, SayuriGTPClient, beginning, digest, discover_sayuri_paths,
    menu, require,
)
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.loom_engine import Learner, Schedule, extend
from mqr.studies.tidal_engine import DIST, public

PLAN = ROOT/'analysis/loom_engine_plan.md'
LOCK = 'cb4a9de6fbc39b5fd0dd74a9dfbea817a816d117d94398d51b6681261379adac'
OUT = DATA/'loom_engine_games.json'
SEEDS = tuple(range(32801,32813))
ORDERS = tuple(itertools.permutations(range(3)))
ARMS = ('active','random','full','fresh')
N = 280


def inputs() -> dict:
    require(digest(PLAN) == LOCK, 'changed design')
    files = [PLAN, ROOT/'experiments/loom_engine.py', ROOT/'mqr/studies/loom_engine.py',
             old.OUT, DATA/'arc_engine_log_games.json', ROOT/'analysis/loom_engine_dev.py']
    return {**old.inputs(), **{str(f.relative_to(ROOT)):digest(f) for f in files}}


def filler(b, domain: int, r: random.Random, visits: np.ndarray) -> int:
    if domain == 2 and len(b.move_history) < AT[-1]:
        h = b.move_history[-1]
        return min(menu(b, r, 12), key=lambda a: DIST[h,a])
    return old.distributed(b,domain,r,visits)


def question(seed: int, j: int, k: int, b) -> list:
    return menu(b,random.Random(834000000 + 1000*seed+10*j+k),16)


def pick_times(k: int, seed: int, j: int) -> list:
    return random.Random(744000000+100*seed+j).sample(range(8),k)


def game(seed: int, j: int, domain: int, arm: str, model: Learner, scheduler: Schedule,
         given: int | None, keys: dict, engine, saved: dict | None) -> dict:
    review = j == 21 or j % 7 == 6
    b, delay = beginning(8100000+seed,j,None)
    r = random.Random(745000000+100*seed+j)
    visits = np.zeros(100,int)
    quota = 0 if review else (scheduler.k if arm == 'active' else given if arm == 'random' else 8)
    require(quota is not None and 0 <= quota <= 8, 'missing quota')
    selected = pick_times(quota,seed,j)
    used, events, recent = 0, [], []
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            code = keys[TEXT[0][(2 if review else 0)+k%2]]['code']
            require(code == 0, 'instruction')
            choices = question(seed,j,k,b)
            x = extend(public(b,delay,choices[:2])[0][choices])
            pick, margin = model.propose(x,choices)
            original = b.copy()
            b.play(choices[pick])
            delay.push(choices[pick])
            # Acquisition is decided *after* commitment. No teacher call on skipped turns.
            if review:
                buy = False
            elif arm == 'active':
                variance, merit = model.utility(x)
                recent.append([variance,merit])
                buy = scheduler.buy(merit,used,k)
            else:
                buy = k in selected
            p = None
            if buy or review:
                p = old.grade(engine,original,choices,saved['events'][k] if saved else None)
            step = model.learn(x,rank_receipt(p)) if buy else 0.
            events.append(dict(choices=choices,pick=pick,margin=margin,buy=buy,p=p,step=step))
            used += int(buy)
        else:
            point = filler(b,domain,r,visits)
            b.play(point)
            if point < 100:
                delay.push(point)
        require(len(b.move_history)<425,'length')
    require(b.move_history[-2:] == [100,100] and len(events) == 8 and quota == used,'completion')
    if recent:
        scheduler.finish(recent)
    return dict(j=j,history=b.move_history,domain=domain,review=review,quota=quota,
                recent=recent,events=events,score=b.score()['margin_black'])


def session(seed: int, keys: dict, engine, previous: dict | None) -> dict:
    order = list(ORDERS[(seed-SEEDS[0])%6])
    paths = {}
    archive = None
    for arm in ARMS:
        model, scheduler = Learner(), Schedule()
        paths[arm] = []
        start = 7 if arm == 'fresh' else 0
        for j in range(start,22):
            if j in (7,14):
                if arm == 'fresh':
                    model = Learner()
                    model.changed = True
                else:
                    if arm == 'full' and j == 7:
                        archive = model.w.copy()
                    model.protect(last=j == 14)
            if j == 21 and arm == 'fresh':
                require(archive is not None,'missing first head')
                model.w = archive.copy()
            domain = order[0 if j == 21 else j//7]
            given = paths['active'][j]['quota'] if arm == 'random' else None
            saved = previous['paths'][arm][j-start] if previous else None
            paths[arm].append(game(seed,j,domain,arm,model,scheduler,given,keys,engine,saved))
        print(seed,arm,sum(g['quota'] for g in paths[arm]),flush=True)
    return dict(order=order,paths=paths)


def panel(index: int, domain: int, engine, prev: dict | None) -> dict:
    b, _ = beginning(8400000+index,0,None)
    r = random.Random(930000000+index)
    visits = np.zeros(100,int)
    for t in range(8,AT[1+index%7]):
        if t in AT:
            a = menu(b,random.Random(931000000+index*100+t),1)[0]
        else:
            a = filler(b,domain,r,visits)
        b.play(a)
    choices = menu(b,random.Random(932000000+index),16)
    p = old.grade(engine,b,choices,prev)
    return dict(history=b.move_history,choices=choices,p=p)


def worker(args: tuple) -> tuple:
    rank,replay = args
    keys = json.loads(TEXTFILE.read_text())['keys']
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(),board_size=10,threads=1,playouts=1))
    streams, tests = {}, {}
    with ctx as engine:
        for seed in SEEDS[rank::2]:
            k = str(seed)
            streams[k] = session(seed,keys,engine,cache['streams'][k] if replay else None)
        for i in range(rank,N,2):
            tests[str(i)] = [panel(i,d,engine,cache['tests'][str(i)][d] if replay else None)
                             for d in range(3)]
    return streams,tests


def main(replay: bool = False) -> None:
    require(OUT.exists() == replay,'existing data require --replay')
    manifest = inputs()
    engine = [digest(path) for path in discover_sayuri_paths()]
    require(engine == json.loads(old.OUT.read_text())['engine'],'teacher')
    started = perf_counter()
    streams, tests = {},{}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for raw, bank in pool.map(worker,[(i,replay) for i in range(2)]):
            streams.update(raw)
            tests.update(bank)
    require(inputs() == manifest and len(streams) == 12 and len(tests) == N,'cohort')
    data = dict(inputs=manifest,engine=engine,streams=streams,tests=tests)
    if replay:
        saved = json.loads(OUT.read_text())
        saved.pop('seconds')
        require(data == saved,'replay')
    else:
        data['seconds'] = perf_counter()-started
        with OUT.open('x') as file:
            file.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    print('verified',perf_counter()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true')
    main(parser.parse_args().replay)
