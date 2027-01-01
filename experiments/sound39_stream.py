"""E39C. Route on the current window's pre-update likelihood, with no monitor queries."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter_ns

import numpy as np

from experiments import sound39_life as life
from mqr.studies.sound39_stream import Sequential, require
from mqr.studies.sound39_student import Pupil

env,run,game,NOISE = life.env,life.run,life.game,life.NOISE
schedule,warm = life.schedule,life.warm
POLICIES = ('one','two','grow')
DIR = env.DATA/'sound39_stream_games'


def inputs() -> dict:
    return {**life.inputs(),**env.lock(('analysis/sound39_stream_plan.md','experiments/sound39_stream.py',
                                         'mqr/studies/sound39_stream.py'))}


def branch(seed: int, policy: str, source: Pupil, e, saved: dict | None=None) -> dict:
    direct = source.book.groups[0].direct
    s = Sequential(deepcopy(source),policy)
    tasks,lang,prompts = schedule(seed)
    rng = random.Random(f'life39-g/{seed}')
    rows,games = [],[]
    prefix = [s.recall(t[1]).tolist() for t in tasks[:6]]
    for j,task in enumerate(tasks[6:]):
        key = task[1]
        s.begin(key)
        path = [s.mean().tolist()]
        for style in rng.sample(range(3),2):
            i = len(games)
            prior = saved['games'][i] if saved else None
            games.append(game(seed+100000,i,task,style,False,s,lang,e,prior,direct,
                              lambda *args:path.append(s.mean().tolist()),j==NOISE))
        tic = perf_counter_ns()
        decision = s.commit()
        cost = perf_counter_ns()-tic
        archive = [s.recall(t[1]).tolist() for t in tasks[:7+j]]
        require(len(path)>1,'unpaid')
        path[-1] = archive[-1]
        rows.append(dict(decision=decision,path=path,archive=archive,ns=cost))
        if saved:
            item = saved['rows'][j]
            for tag in ('choice','index','active','fees','fits','count'):
                require(item['decision'].get(tag)==decision.get(tag),'choice mismatch')
            np.testing.assert_allclose(item['decision']['predictions'],decision['predictions'],
                                       atol=1.e-9,rtol=0.)
            for tag in ('path','archive'):
                np.testing.assert_allclose(item[tag],rows[-1][tag],atol=1.e-8,rtol=0.)
        if j in (2,7):
            i = len(games)
            prior = saved['games'][i] if saved else None
            games.append(game(seed+100000,i,tasks[int(j==7)],rng.randrange(3),True,s,lang,e,prior,direct))
    return dict(games=games,rows=rows,initial=prefix,prompts=prompts,peak=s.peak,end=s.memory())


def worker(job: tuple) -> int:
    seed,lock,replay = job
    path = DIR/f'{seed}.json'
    prev = json.loads(path.read_bytes()) if replay else None
    if prev:
        require(prev['inputs']==lock and prev['seed']==seed,'source mismatch')
    source = warm(seed)
    tasks,_,_ = schedule(seed)
    ctx = nullcontext() if prev else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        arms = {m:branch(seed,m,source,e,prev['arms'][m] if prev else None)
                for m in POLICIES}
    if not prev:
        require(lock==inputs(),'changed inputs')
        with path.open('x') as f:
            json.dump(dict(seed=seed,inputs=lock,arms=arms),f,
                      separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,choices=range(1,6),default=4)
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    keys = inputs()
    jobs = []
    for number in run.SEEDS:
        file = DIR/f'{number}.json'
        if not args.replay and file.exists():
            require(json.loads(file.read_bytes())['inputs']==keys,'log mismatch')
        else:
            jobs.append((number,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for finished in pool.map(worker,jobs):
            print(finished,flush=True)
