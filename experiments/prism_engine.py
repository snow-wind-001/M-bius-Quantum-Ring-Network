"""E33. Acquire one paid judgment after commitment, then test on three simultaneous criteria."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter

import numpy as np

from experiments import loom_engine as old
from experiments.dune_engine import (
    AT,DATA,ROOT,SayuriGTPClient,beginning,digest,discover_sayuri_paths,menu,require,
)
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.loom_engine import extend
from mqr.studies.prism_engine import Student
from mqr.studies.reef_engine import CONTACT
from mqr.studies.tidal_engine import public

PLAN = ROOT/'analysis/prism_engine_plan.md'
LOCK = '73e958f225e662f1a8400862ec5f7b3f825c66e4b208127645508495bd4ef3d0'
OUT = DATA/'prism_engine_corrected_games.json'
SEEDS = tuple(range(34901,34913))
ARMS = ('bridge','cold','carry')
N = 280
THREADS = 3


def inputs() -> dict:
    require(digest(PLAN)==LOCK,'plan')
    files = [PLAN,old.OUT,ROOT/'analysis/prism_engine_correction.md',ROOT/'experiments/prism_engine.py',ROOT/'mqr/studies/prism_engine.py']
    return {**old.inputs(), **{str(f.relative_to(ROOT)):digest(f) for f in files}}


def channels(response: str) -> np.ndarray:
    """[3,100] integer channels. A common denominator of 12 avoids rounding neighbor ties."""
    lines = [s.strip() for s in response.splitlines()]

    def field(name: str) -> np.ndarray:
        p = lines.index(name)+1
        grid = np.array([[float(v) for v in line.split()] for line in lines[p:p+10]])
        require(grid.shape==(10,10) and np.isfinite(grid).all(),'GTP grid')
        return np.rint(grid.ravel()*1.e6).astype(np.int64)

    p,o = field('probabilities:'),field('ownership:')
    require((p>=0).all() and np.abs(o).max()<=1000000,'invalid GTP values')
    around = (CONTACT @ o).astype(np.int64)*(12//CONTACT.sum(1).astype(np.int64))
    return np.stack((p,o,around))


def receipt(engine, b, choices: list, task: int | None) -> list:
    """Student receipts contain one rank vector. Three vectors are returned only to the examiner."""
    require(b.to_play==1,'black decisions')
    engine.sync_board(b)
    data = channels(engine.command('sayuri-raw_nn'))[:,choices]
    if task is None:
        return [rank_receipt(row) for row in data]
    return rank_receipt(data[task])


def lesson(seed: int, game: int, order: list) -> tuple:
    if game>=21:
        t = game-21
        return order[t],(seed+t+1)%3,True
    t,j = divmod(game,7)
    return order[t],(seed+t)%3 if j==6 else j%3,j==6


def purchase(game: int, k: int) -> bool:
    return game<21 and game%7<6 and (k%2)==((game%7)//3)


def play(seed: int, j: int, order: list, pupil: Student, engine, saved: dict | None) -> dict:
    task,domain,review = lesson(seed,j,order)
    b,delay = beginning(9000000+seed,j,None)
    r = random.Random(974100000+seed*100+j)
    visits = np.zeros(100,int)
    events = []
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            points = menu(b,random.Random(985100000+1000*seed+j*10+k),16)
            x = extend(public(b,delay,points[:2])[0][points])
            pick,margin = pupil.choose(task,x,points)
            original = b.copy()
            b.play(points[pick])
            delay.push(points[pick])
            paid = purchase(j,k)
            ranks = None
            if paid or review:
                ranks = (saved['events'][k]['ranks'] if saved else
                         receipt(engine,original,points,task))
            step = pupil.learn(task,x,ranks) if paid else 0.
            events.append(dict(choices=points,pick=pick,margin=margin,ranks=ranks,buy=paid,step=step))
        else:
            point = old.filler(b,domain,r,visits)
            b.play(point)
            if point<100:
                delay.push(point)
        require(len(b.move_history)<425,'length')
    require(b.move_history[-2:]==[100,100] and len(events)==8,'terminal')
    return dict(history=b.move_history,task=task,domain=domain,review=review,
                events=events,j=j,score=b.score()['margin_black'])


def session(seed: int,engine,cache: dict | None) -> dict:
    order = list(old.ORDERS[(seed-SEEDS[0])%6])
    original = Student('bridge',seed,order[0])
    paths = {}
    for mode in ('source',*ARMS):
        start,stop = (0,7) if mode=='source' else (7,23)
        pupil = original if mode=='source' else deepcopy(original)
        if mode!='source':
            pupil.mode = mode
        paths[mode] = []
        for j in range(start,stop):
            if j in (7,14):
                pupil.switch(order[j//7],j==14)
            saved = cache['paths'][mode][j-start] if cache else None
            paths[mode].append(play(seed,j,order,pupil,engine,saved))
    return dict(order=order,paths=paths)


def panel(i: int, domain: int, engine, saved: dict | None) -> dict:
    b,_ = beginning(9400000+i,0,None)
    r = random.Random(991000000+i)
    visits = np.zeros(100,int)
    for t in range(8,AT[1+i%7]):
        if t in AT:
            a = menu(b,random.Random(991100000+i*100+t),1)[0]
        else:
            a = old.filler(b,domain,r,visits)
        b.play(a)
    points = menu(b,random.Random(989400000+i),16)
    ranks = saved['ranks'] if saved else receipt(engine,b,points,None)
    return dict(history=b.move_history,choices=points,ranks=ranks)


def worker(args: tuple) -> tuple:
    rank,replay = args
    previous = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(),board_size=10,threads=1,playouts=1))
    streams,tests = {},{}
    with ctx as e:
        for seed in SEEDS[rank::THREADS]:
            k = str(seed)
            streams[k] = session(seed,e,previous['streams'][k] if previous else None)
            print('completed',seed,flush=True)
        for i in range(rank,N,THREADS):
            tests[str(i)] = [panel(i,d,e,previous['tests'][str(i)][d] if previous else None)
                             for d in range(3)]
    return streams,tests


def main(replay: bool = False) -> None:
    require(replay==OUT.exists(),'existing acquisition requires --replay')
    manifest = inputs()
    engine = [digest(p) for p in discover_sayuri_paths()]
    require(engine==json.loads(old.OUT.read_text())['engine'],'teacher')
    start = perf_counter()
    streams,tests = {},{}
    with ProcessPoolExecutor(max_workers=THREADS) as pool:
        for block,bank in pool.map(worker,[(i,replay) for i in range(THREADS)]):
            streams.update(block)
            tests.update(bank)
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
