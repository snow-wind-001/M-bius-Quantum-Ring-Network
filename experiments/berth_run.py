"""E37. Nine unseen queries per student. Real engine judgements after action and purchase."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter_ns

import numpy as np

from experiments import berth_board as env
from mqr.studies.berth_student import Field, SnapshotRing, design
from mqr.studies.harbor_engine import proposal

DIRECTORY = env.DATA / 'berth_games'
PRICE = json.loads((env.DATA/'cove_engine_query_dev.json').read_bytes())['price']
ARMS = ('keep','reset','fresh')


def inputs() -> dict:
    return env.lock(('experiments/berth_run.py','mqr/studies/berth_student.py',
                     'mqr/studies/pier_engine.py','mqr/studies/harbor_engine.py',
                     'mqr/studies/keel_agent.py','mqr/studies/cove_student.py',
                     'mqr/studies/cove_engine.py','analysis/results/cove_engine_query_dev.json'))


def play(seed: int, model: Field, game: int, style: int, task: tuple, review: bool,
         language: dict, engine, saved: dict | None, direct: bool, after) -> dict:
    target, words, _ = task
    time, space = [language[w] for w in words]
    b,delay = env.beginning(12000000+seed, game, None)
    ring = SnapshotRing(direct)
    rng = random.Random(704000000 + 100*seed + game)
    visits = np.zeros(100,int)
    records = []
    while not b.game_over:
        t = len(b.move_history)
        if t <= 48 and t%4 == 0:
            ring.push(b,delay)
        if t in env.TIMES:
            k = env.TIMES.index(t)
            prev = saved['events'][k] if saved is not None else None
            pts = env.menu(b,random.Random(724000000 + 1000*seed + 10*game + k),16)
            start = perf_counter_ns()
            observed,recent = ring.read(time)
            x = design(observed,recent,pts,space)
            w = model.recall(words) if review else model.w
            act, margin = proposal(x,w,pts)
            selected = (game+k)%2==0 and not review
            infer = perf_counter_ns()
            score = model.value(x) if selected else None
            buy = selected and score >= PRICE
            stop = perf_counter_ns()
            b.play(pts[act])
            delay.push(pts[act])
            receipt = None
            change = None
            elapsed = 0
            if buy or review:
                receipt = (prev['ranks'] if saved is not None else
                           env.referee(engine,b.move_history[:-1],target[0],pts,(target[1],))[0])
                if buy:
                    tic = perf_counter_ns()
                    change = list(model.learn(x,receipt))
                    elapsed = perf_counter_ns()-tic
                    if after is not None:
                        after(model, x, receipt)
            rec = dict(points=pts, act=act, margin=margin, buy=buy, score=score,
                       ranks=receipt, change=change, ns=[infer-start,stop-infer,elapsed])
            if prev is not None:
                for field in ('points','act','buy','ranks'):
                    env.require(rec[field]==prev[field], f'replay {field}')
                for field in ('margin','score','change'):
                    if rec[field] is not None:
                        np.testing.assert_allclose(rec[field],prev[field],atol=1.e-8,rtol=1.e-8)
            records.append(rec)
        else:
            p = env.prism_engine.old.filler(b,style,rng,visits)
            b.play(p)
            delay.push(p)
        env.require(len(b.move_history)<425,'long game')
    env.require(len(records)==8 and b.move_history[-2:]==[100,100],'game end')
    if saved is not None:
        env.require(saved['history']==b.move_history and saved['style']==style and
                    saved['review']==review, 'replay game')
    return dict(history=b.move_history,style=style,review=review,events=records)


def rollout(seed: int, mode: str, language: dict, engine=None, replay: dict | None = None,
            direct: bool = False, observer=None) -> dict:
    model = Field(mode,seed,direct)
    tasks = env.curriculum(seed)
    rng = random.Random(f'fill/{seed}')
    games = []
    counts = []

    def visit(stage, *data):
        if observer is not None:
            observer(i,stage,model,*data)

    def game(style: int, index: int, review: bool):
        n = len(games)
        saved = replay['games'][n] if replay is not None else None
        def paid(current,x,receipt):
            visit('paid',x,receipt)
        g = play(seed,model,n,style,tasks[index],review,language,engine,saved,direct,paid)
        games.append(g)

    for i,(_, words, _) in enumerate(tasks):
        model.begin(words)
        visit('begin')
        for style in rng.sample(range(3),3):
            game(style,i,False)
        counts.append(model.seal())
        visit('end')
        if i%3 == 2:
            game(rng.randrange(3),i//3,True)
    if replay is not None:
        env.require(counts==replay['counts'] and model.updates==replay['updates'],'replay counts')
    return dict(games=games,counts=counts,updates=model.updates,peak=model.peak,
                final=model.measure(),drift=model.drift)


def load(seed: int, lock: dict) -> dict:
    record = json.loads((DIRECTORY/f'{seed}.json').read_bytes())
    env.require(record['seed']==seed and record['inputs']==lock, 'teacher log mismatch')
    return record['arms']


def worker(job: tuple) -> int:
    seed, lock, replay = job
    old = load(seed,lock) if replay else None
    language = env.lang.load()
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as engine:
        arms = {m:rollout(seed, m, language, engine, old[m] if replay else None) for m in ARMS}
    if not replay:
        env.require(lock==inputs(),'changed source')
        with (DIRECTORY/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=lock,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--replay',action='store_true')
    p.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    args = p.parse_args()
    DIRECTORY.mkdir(exist_ok=True)
    lock = inputs()
    todo = []
    for seed in env.SEEDS:
        if not args.replay and (DIRECTORY/f'{seed}.json').exists():
            load(seed,lock)
        else:
            todo.append((seed,lock,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed in pool.map(worker,todo):
            print(seed,flush=True)


if __name__ == '__main__':
    main()
