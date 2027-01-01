"""Matched live E40A trials with pre-action stopping and separate review costs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np

from experiments import sound39_run as base
from mqr.studies.inlet40_student import ARMS, BIAS, THRESHOLD, WEIGHTS, Learner, require

env,run,scene = base.env,base.run,base.scene
SEEDS = tuple(range(40101,40119))
DIR = env.DATA/'inlet40_games'


def inputs() -> dict:
    fit = json.loads((env.DATA/'inlet40_fit.json').read_bytes())
    require(np.array_equal(fit['weights'],WEIGHTS) and fit['threshold']==THRESHOLD and
            fit['intercept']==BIAS,'unmatched gate')
    return {**base.inputs(), **env.lock(('mqr/studies/inlet40_features.py',
        'mqr/studies/inlet40_student.py','experiments/inlet40_run.py','analysis/inlet40_fit_plan.md',
        'analysis/inlet40_fit.py','analysis/results/inlet40_fit.json','analysis/inlet40_plan.md',
        'analysis/inlet40_panel.md','experiments/inlet40_panel.py'))}


def rollout(seed: int, mode: str, engine=None, saved: dict | None=None,
            direct: bool=False, observer=None) -> dict:
    learner = Learner(mode,direct)
    rng = random.Random(f'court38/{seed}')
    games,rows = [],[]
    tasks = scene.tasks(seed)
    lang = env.lang.load()

    def notify(phase,*args):
        if observer:
            observer(i,phase,learner,*args)

    def play(k,style,review):
        j = len(games)
        prior = None if saved is None else saved['games'][j]
        games.append(base.game(seed,j,tasks[k],style,review,learner,lang,engine,prior,direct,
                               lambda *args:notify('paid',*args)))

    for i,(_,words,_,_) in enumerate(tasks):
        learner.begin(words)
        notify('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        require(learner.opportunities==16,'incomplete course')
        paid = len(learner.cards)
        margin = learner.seal()
        current = dict(paid=paid,margin=margin,weights=learner.maps[words].tolist(),
                       stopped_at=learner.stopped_at,would_stop_at=learner.would_stop_at,
                       estimate=learner.stop_estimate)
        if saved is not None:
            prev = saved['lessons'][i]
            for k in ('paid','stopped_at','would_stop_at'):
                require(current[k]==prev[k],'wrong stop or bill')
            for k in ('weights','margin','estimate'):
                if prev[k] is not None:
                    np.testing.assert_allclose(current[k],prev[k],atol=1.e-8,rtol=0.)
                else:
                    require(current[k] is None,'unexpected estimate')
        rows.append(current)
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
    for left,right in [('bank','solo'), ('keep','reset')]:
        for a,b in zip(arms[left]['games'][:2],arms[right]['games'][:2],strict=True):
            require(a['history']==b['history'],'initial histories')
            for x,y in zip(a['events'],b['events'],strict=True):
                require(all(x[k]==y[k] for k in ('points','ij','act','buy','bit')),'initial response')
    if not replay:
        require(keys==inputs(),'changed inputs')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,default=4,choices=range(1,7))
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    lock = inputs()
    todo = []
    for s in SEEDS:
        if not args.replay and (DIR/f'{s}.json').exists():
            run.load(s,lock,DIR)
        else:
            todo.append((s,lock,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for number in pool.map(worker,todo):
            print(number,flush=True)
