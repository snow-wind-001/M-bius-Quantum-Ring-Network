"""E45. Hold three combinations until the end of four unannounced switches."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np
import torch

from experiments import quay44_run as ref
from experiments.quay44_cycle import REVIEW
from mqr.studies.soundings45_student import actor, require

env = ref.ref.env
SEEDS = tuple(range(45101,45119))
ARMS = ('more_memory','more_fresh','pair_memory','pair_fresh','pair_joint','pair_reset')
DIR = env.DATA/'soundings45_games'


def sources(model: str) -> dict:
    """Bind the language cache, public rules and applicable model to every receipt."""
    require(model in ('more','pair'), 'unknown readout')
    inputs = {**ref.sources(), **env.lock(('analysis/soundings45_plan.md',
              'experiments/quay44_cycle.py','mqr/studies/soundings45_student.py',
              'experiments/soundings45_run.py'))}
    if model == 'pair':
        from experiments import soundings45_fit as fit
        inputs.update(fit.dependencies())
        inputs.update(env.lock(('analysis/results/soundings45_fit.json',)))
    return inputs


def curriculum(seed: int) -> list:
    """Only the examiner sees assignments, sign, shift or period."""
    base = ref.tasks(seed,False)
    rng = random.Random(f'soundings45/{seed}')
    names = ('青','橙','紫')
    change = rng.choice((-1,1))
    out = []
    for i, block in enumerate((0,1,0,1,0,2)):
        shift = (0,change,0,-change,0,0)[i]
        for j in rng.sample(range(3),3):
            truth,(axis,key,cue) = base[block*3+j]
            key = names[(names.index(key)+shift)%3]
            out.append(((*truth[:2],rng.choice((-1,1))), (axis,key,cue)))
    require(len({r[:2] for r,_ in out[:-3]})==6 and len({r[:2] for r,_ in out})==9,
            'new combinations')
    return out


def rollout(seed: int, mode: str, model=None, engine=None, saved: dict | None = None,
            direct: bool = False, observer=None) -> dict:
    student = actor(mode, direct)
    words = env.lang.load()
    tasks = curriculum(seed)
    rng = random.Random(f'soundings45/style/{seed}')
    games, rows = [], []

    def observe(phase, *args):
        if observer:
            observer(i,phase,student)

    def play(k, review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(ref.ref.play(seed,n,k,tasks[k],rng.randrange(3),review,student,
                                   words,model,engine,old,observe))

    for i,(_,(_,key,_)) in enumerate(tasks):
        student.begin(key)
        observe('begin')
        start = student.post.tolist()
        play(i,False)
        require(student.count == 8 and 2 <= len(student.cards) <= 4, 'bad cost')
        row = dict(start=start,post=student.post.tolist(),paid=len(student.cards))
        student.seal()
        observe('end')
        row.update(weights=student.recall(i).tolist(),margin=float(student.read(i)[9]))
        if hasattr(student,'credit'):
            row['credit'] = student.credit.tolist()
        if saved:
            for k,v in row.items():
                np.testing.assert_allclose(v,saved['lessons'][i][k],rtol=0.,atol=1.e-9)
        rows.append(row)
        if i%3==2:
            play(REVIEW[i//3],True)
    require(len(games)==24 and len(student.blocks)==3,'incomplete record')
    guard = dict(checks=student.checked,clips=student.clips,ratio=student.minimum,
                 reversed=student.reversed)
    if saved:
        for k,v in guard.items():
            require(abs(saved['guard'][k]-v)<1.e-7,'guard')
    return dict(games=games, lessons=rows, guard=guard, peak=student.peak, end=student.memory())


def load(seed: int, arm: str, keys: dict) -> dict:
    blob = json.loads((DIR/f'{seed}_{arm}.json').read_bytes())
    require(blob['seed']==seed and blob['arm']==arm and keys==blob['inputs'],'input mismatch')
    return blob


def one(job: tuple) -> tuple:
    seed,arm,keys,replay = job
    name,mode = arm.split('_')
    path = DIR/f'{seed}_{arm}.json'
    old = load(seed,arm,keys) if replay else None
    if name == 'more':
        model = ref.ref.Predictor('more')
    else:
        from experiments.soundings45_fit import Paired
        model = Paired(name)
    with (nullcontext() if replay else env.SayuriGTPClient(
            *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as teacher:
        record = rollout(seed,mode,model,teacher,old['record'] if old else None)
    direct = rollout(seed,mode,saved=record,direct=True)
    control = {k:direct[k] for k in ('peak','end')}
    if old:
        require(control == old['control'], 'resource check')
    else:
        require(sources(name)==keys,'changed inputs')
        with path.with_suffix('.partial').open('x') as f:
            json.dump(dict(seed=seed,arm=arm,record=record,control=control,inputs=keys),
                      f,separators=(',',':'),allow_nan=False)
        path.with_suffix('.partial').rename(path)
    return seed,arm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('model',choices=('more','pair'))
    parser.add_argument('--jobs',type=int,default=3,choices=range(1,7))
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    keys = sources(args.model)
    DIR.mkdir(exist_ok=True)
    require(json.loads((env.DATA/'crossing42_fit_more.json').read_bytes())['inputs']
            ==ref.ref.scale.inputs('more'),'changed more training')
    jobs = []
    for seed in SEEDS:
        for arm in ARMS:
            if arm.startswith(args.model+'_'):
                if not args.replay and (DIR/f'{seed}_{arm}.json').exists():
                    load(seed,arm,keys)
                else:
                    jobs.append((seed,arm,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(one,jobs):
            print(*result,flush=True)


if __name__=='__main__':
    main()
