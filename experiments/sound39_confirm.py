"""Fresh matched verification of the E39 field policy and its reset control."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np

from experiments import sound39_run as primary
from mqr.studies.sound39_student import Pupil, require

env,scene,run = primary.env,primary.scene,primary.run
SEEDS = tuple(range(39401,39419))
DIR = env.DATA/'sound39_confirm_games'
ARMS = ('bank','solo')


def inputs() -> dict:
    return {**primary.inputs(),**env.lock(('analysis/sound39_confirm_plan.md',
                    'experiments/sound39_confirm.py','analysis/results/sound39_score.json'))}


def student_for(mode: str, direct: bool=False) -> Pupil:
    require(mode in ARMS,'mode')
    student = Pupil('field' if mode=='bank' else 'solo',direct)
    student.risk = False
    return student


def rollout(seed: int,mode: str,engine=None,saved: dict | None=None,
            direct: bool=False,observer=None) -> dict:
    student = student_for(mode,direct)
    rng = random.Random(f'court38/{seed}')
    games,rows = [],[]
    tasks = scene.tasks(seed)
    lang = env.lang.load()

    def notify(phase,*args):
        if observer:
            observer(i,phase,student,*args)

    def play(k,style,review):
        j = len(games)
        old = saved['games'][j] if saved else None
        games.append(primary.game(seed,j,tasks[k],style,review,student,lang,engine,old,direct,
                                  lambda *args:notify('paid',*args)))

    for i,(_,words,_,_) in enumerate(tasks):
        student.begin(words)
        notify('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        paid = len(student.cards)
        margin = student.seal()
        rows.append(dict(paid=paid,margin=margin,weights=student.maps[words].tolist()))
        if saved:
            row = saved['lessons'][i]
            np.testing.assert_allclose(row['weights'],student.maps[words],atol=1.e-8,rtol=0.)
            require(row['paid']==paid and abs(row['margin']-margin)<1.e-8,'course mismatch')
        notify('end')
        if i%3==2:
            play(i//3,rng.randrange(3),True)
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory())


def worker(job: tuple) -> int:
    seed,lock,replay = job
    old = run.load(seed,lock,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as engine:
        arms = {m:rollout(seed,m,engine,old[m] if old else None) for m in ARMS}
    for a,b in zip(arms['bank']['games'][:2],arms['solo']['games'][:2],strict=True):
        require(a['history']==b['history'],'different initial histories')
        for x,y in zip(a['events'],b['events'],strict=True):
            require(all(x[k]==y[k] for k in ('points','ij','act','buy','bit')),'initial mismatch')
    if not replay:
        require(lock==inputs(),'changed inputs')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=lock,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,default=4,choices=range(1,5))
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    lock = inputs()
    jobs = []
    for n in SEEDS:
        if not args.replay and (DIR/f'{n}.json').exists():
            run.load(n,lock,DIR)
        else:
            jobs.append((n,lock,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for n in pool.map(worker,jobs):
            print(n,flush=True)
