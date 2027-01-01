"""E38C collector. Stronger ownership criterion, uniform tie order and learned dispersion."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

from experiments import estuary38_general_board as scene
from mqr.studies.estuary38_general import Adaptive,K,require

run,env = scene.base,scene.env
DIR = env.DATA/'estuary38_general_games'


def inputs() -> dict:
    return {**scene.inputs(),**env.lock(('mqr/studies/estuary38_general.py',
                                        'experiments/estuary38_general.py'))}


def rollout(seed: int,mode: str,engine=None,saved: dict | None=None,
            direct: bool=False,observer=None) -> dict:
    student = Adaptive(mode,direct)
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
        games.append(run.game(seed,j,tasks[k],style,review,student,lang,engine,old,direct,
                              lambda *args:notify('paid',*args)))

    for i,(_,words,_,_) in enumerate(tasks):
        student.begin(words)
        notify('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        paid = len(student.cards)
        end = student.seal()
        rows.append(dict(paid=paid,margin=end,confidence=float(student.p[:K].sum())))
        if saved:
            row = saved['lessons'][i]
            require(row['paid']==paid and abs(row['margin']-end)<1.e-8 and
                    abs(row['confidence']-rows[-1]['confidence'])<1.e-8,'course mismatch')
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
        arms = {m:rollout(seed,m,engine,old[m] if old else None) for m in run.ARMS}
    if not replay:
        require(lock==inputs(),'changed inputs')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=lock,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    lock = inputs()
    jobs = []
    for s in scene.SEEDS:
        if not args.replay and (DIR/f'{s}.json').exists():
            run.load(s,lock,DIR)
        else:
            jobs.append((s,lock,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for s in pool.map(worker,jobs):
            print(s,flush=True)
