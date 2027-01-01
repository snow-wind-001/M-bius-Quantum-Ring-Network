"""E44B. Six periods of repeated personalized instruction with genuine engine responses."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
import json
import random

import numpy as np
import torch

from experiments import quay44_run as ref
from mqr.studies.quay44_memory import learner, require

env = ref.ref.env
SEEDS = tuple(range(44201,44219))
ARMS = ('linked','free','target','solo')
DIR = env.DATA/'quay44_cycle_games'
REVIEW = (0,1,2,3,6,9)


def sources() -> dict:
    return {**ref.sources(),**env.lock(('analysis/quay44_cycle_plan.md',
                'mqr/studies/quay44_memory.py','experiments/quay44_cycle.py'))}


def curriculum(seed: int) -> tuple:
    """Teacher generator. No schedule, permutation, sign or RNG seed goes to the learner."""
    rng = random.Random(f'quay44/cycle/{seed}')
    labels = random.Random(f'alias/{seed}').sample(('青','橙','紫'),3)
    periods = ['change','base','conflict']
    periods.insert(rng.randrange(4),'base')
    periods = ['base', *periods, 'base']
    step = rng.choice((-1,1))
    bad = rng.choice([f for f in product(range(3),repeat=3) if len(set(f))<3])
    tasks = []
    raw = ref.tasks(seed,False)+ref.tasks(seed+1000,False)
    for i,(truth,(axis,_,cue)) in enumerate(raw):
        role = periods[i//3]
        j = truth[axis]
        k = (j+step)%3 if role == 'change' else bad[j] if role == 'conflict' else j
        tasks.append((truth,(axis,labels[k],cue)))
    assert sum(a!=b for a,b in zip(periods,periods[1:])) == 4
    return tasks,periods


def rollout(seed: int, mode: str, model=None, engine=None, saved: dict | None = None,
            direct: bool = False, observer=None) -> dict:
    current = learner(mode,direct)
    tasks,_ = curriculum(seed)
    rng = random.Random(f'quay44/style/{seed}')
    cues = env.lang.load()
    rows,games = [],[]

    def observe(phase,*args):
        if observer:
            observer(i,phase,current)

    def play(k,review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(ref.ref.play(seed,n,k,tasks[k],rng.randrange(3),review,current,
                                   cues,model,engine,old,observe))

    for i,(_,(_,key,_)) in enumerate(tasks):
        current.begin(key)
        start = current.post.copy()
        observe('begin')
        play(i,False)
        require(current.count == 8 and 2 <= len(current.cards) <= 4,'payments')
        row = dict(start=start.tolist(),post=current.post.tolist(),paid=len(current.cards))
        current.seal()
        row.update(weights=current.recall(i).tolist(),margin=float(current.read(i)[9]))
        observe('end')
        if saved:
            for k,v in row.items():
                np.testing.assert_allclose(v,saved['lessons'][i][k],atol=1.e-9,rtol=0.)
        rows.append(row)
        if i%3 == 2:
            play(REVIEW[i//3],True)
    guard = dict(checks=current.checked,clips=current.clips,ratio=current.minimum,
                 reversed=current.reversed)
    if saved:
        for k,v in guard.items():
            require(abs(v-saved['guard'][k])<1.e-7,'guard')
    require(len(games)==24 and len(current.blocks)==3,'extent')
    return dict(games=games,lessons=rows,peak=current.peak,end=current.memory(),guard=guard)


def load(seed: int, mode: str, keys: dict) -> dict:
    obj = json.loads((DIR/f'{seed}_{mode}.json').read_bytes())
    require(obj['seed']==seed and obj['mode']==mode and obj['inputs']==keys,'source mismatch')
    return obj


def one(job: tuple) -> tuple:
    seed,mode,keys,replay = job
    path = DIR/f'{seed}_{mode}.json'
    old = load(seed,mode,keys)['record'] if replay else None
    model = ref.ref.Predictor('more')
    with (nullcontext() if replay else env.SayuriGTPClient(
            *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as engine:
        record = rollout(seed,mode,model,engine,saved=old)
    alt = rollout(seed,mode,saved=record,direct=True)
    control = dict(peak=alt['peak'],end=alt['end'])
    if not replay:
        require(sources()==keys,'changed inputs')
        with path.with_suffix('.partial').open('x') as f:
            json.dump(dict(seed=seed,mode=mode,inputs=keys,control=control,record=record),f,
                      allow_nan=False,separators=(',',':'))
        path.with_suffix('.partial').rename(path)
    else:
        require(control==load(seed,mode,keys)['control'],'control resources')
    return seed,mode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=3,choices=range(1,7))
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    keys = sources()
    torch.set_num_threads(1)
    DIR.mkdir(exist_ok=True)
    report = json.loads((env.DATA/'crossing42_fit_more.json').read_bytes())
    require(report['inputs']==ref.ref.scale.inputs('more'),'pretraining integrity')
    todo = []
    for seed in SEEDS:
        for mode in ARMS:
            if not args.replay and (DIR/f'{seed}_{mode}.json').exists():
                load(seed,mode,keys)
            else:
                todo.append((seed,mode,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed,mode in pool.map(one,todo):
            print(seed,mode,flush=True)


if __name__ == '__main__':
    main()
