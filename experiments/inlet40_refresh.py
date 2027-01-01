"""E40D. Matched independent re-execution on E40B starts with paid patrols."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np

from experiments import inlet40_change as prior
from mqr.studies.inlet40_refresh import Patrol, require

env,run,SEEDS = prior.env,prior.run,prior.SEEDS
DIR = env.DATA/'inlet40_refresh_games'
ARMS = ('watch','recent')


def inputs() -> dict:
    return {**prior.inputs(),**env.lock(('mqr/studies/inlet40_refresh.py',
        'experiments/inlet40_refresh.py','analysis/inlet40_refresh_plan.md',
        'analysis/results/inlet40_change_score.json'))}


def timing(seed: int,i: int) -> int:
    return random.Random(f'patrol40/{seed}/{i}').randrange(16)


def rollout(seed: int,mode: str,engine=None,saved: dict | None=None,
            direct: bool=False,observer=None) -> dict:
    learner = Patrol(mode,direct)
    tasks = prior.syllabus(seed)
    rng = random.Random(f'change40/{seed}')
    games,rows = [],[]

    def notify(phase,*args):
        if observer:
            observer(i,phase,learner,*args)

    def play(k,style,review):
        j = len(games)
        old = saved['games'][j] if saved else None
        games.append(prior.game(seed,j,tasks[k],style,review,learner,engine,old,notify))

    for i,(_,key,_) in enumerate(tasks):
        slot = timing(seed,i)
        learner.begin(key,slot)
        notify('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        paid = len(learner.cards)
        require(learner.position==16 and paid>=1,'missing patrol')
        margin = learner.seal()
        rows.append(dict(paid=paid,margin=margin,weights=learner.w.tolist(),slot=slot,extra=learner.forced))
        if saved:
            row = saved['lessons'][i]
            np.testing.assert_allclose(row['weights'],learner.w,atol=1.e-8,rtol=0.)
            require(row['paid']==paid and abs(row['margin']-margin)<1.e-8 and
                    row['slot']==slot and row['extra']==learner.forced,'lesson replay')
        notify('end')
        if i%3==2:
            play(i//3,rng.randrange(3),True)
    return dict(games=games,lessons=rows,peak=learner.peak,end=learner.memory())


def worker(job: tuple) -> int:
    seed,keys,replay = job
    old = run.load(seed,keys,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as engine:
        arms = {m:rollout(seed,m,engine,old[m] if old else None) for m in ARMS}
    for a,b in zip(arms['watch']['games'][:2],arms['recent']['games'][:2],strict=True):
        require(a['history']==b['history'],'first lesson mismatch')
        for x,y in zip(a['events'],b['events'],strict=True):
            require(all(x[k]==y[k] for k in ('points','ij','act','buy','bit')),'initial action')
    if not replay:
        require(keys==inputs(),'changed inputs')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=4)
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    keys = inputs()
    jobs = []
    for s in SEEDS:
        if not args.replay and (DIR/f'{s}.json').exists():
            run.load(s,keys,DIR)
        else:
            jobs.append((s,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for n in pool.map(worker,jobs):
            print(n,flush=True)
