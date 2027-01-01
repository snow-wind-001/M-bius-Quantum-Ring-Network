"""E44. Compare second questions using new students and real paid teacher feedback."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np
import torch

from experiments import tide43_run as ref
from experiments.tide43_switch import tasks
from mqr.studies.quay44_student import actor, require

SEEDS = tuple(range(44101, 44119))
DIR = ref.env.DATA/'quay44_games'
ARMS = ('target', 'joint', 'random', 'solo', 'target_shift', 'joint_shift', 'random_shift')


def sources() -> dict:
    return {**ref.sources(),**ref.env.lock(('analysis/quay44_plan.md',
            'mqr/studies/tide43_mixture.py','experiments/tide43_switch.py',
            'mqr/studies/tide43_short.py','mqr/studies/tide43_adjoint.py','mqr/studies/quay44_student.py', 'experiments/quay44_run.py'))}


def rollout(seed: int, mode: str, model=None, engine=None, saved: dict | None=None,
            observer=None, direct: bool=False) -> dict:
    student = actor(mode.split('_')[0], direct, seed)
    lessons = tasks(seed, mode.endswith('_shift'))
    cues = ref.env.lang.load()
    rng = random.Random(f'stream42/{seed}')
    rows,games = [],[]

    def observe(phase,*args):
        if observer:
            observer(i,phase,student,*args)

    def game(idx,style,review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(ref.play(seed,n,idx,lessons[idx],style,review,student,cues,model,engine,old,observe))

    for i,(_,(_,label,_)) in enumerate(lessons):
        student.begin(label)
        extra = {}
        if mode!='solo':
            extra['start'] = student.credit.tolist()
        observe('begin')
        for style in rng.sample(range(3),2):
            game(i,style,False)
        paid = len(student.cards)
        require(student.count==16 and 2<=paid<=4,'bill')
        post = student.post.tolist()
        student.seal()
        if mode!='solo':
            extra['end'] = student.credit.tolist()
        row = dict(weights=student.recall(i).tolist(),post=post,paid=paid,
                   margin=float(student.read(i)[9]),**extra)
        if saved:
            original = saved['lessons'][i]
            require(original.keys()==row.keys(),'different summary')
            for k,v in row.items():
                np.testing.assert_allclose(v,original[k],atol=1.e-9,rtol=0.)
        rows.append(row)
        observe('end')
        if i%3==2:
            game(i//3,rng.randrange(3),True)
    guard = dict(checks=student.checked,clips=student.clips,ratio=student.minimum,
                 reversed=student.reversed)
    if saved:
        for k,v in guard.items():
            require(abs(saved['guard'][k]-v)<1.e-7,'protection')
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory(),guard=guard)


def replay_shifted_solo(seed: int, record: dict) -> None:
    student = actor('solo')
    lessons = tasks(seed,True)
    obj = random.Random(f'stream42/{seed}')
    cues = ref.env.lang.load()
    def game(idx,style,review):
        nonlocal n
        old = record['games'][n]
        ref.play(seed,n,idx,lessons[idx],style,review,student,cues,None,None,old,lambda *args:None)
        n += 1
    n = 0
    for i,(_,(_,label,_)) in enumerate(lessons):
        student.begin(label)
        for style in obj.sample(range(3),2):
            game(i,style,False)
        student.seal()
        np.testing.assert_allclose(student.recall(i),record['lessons'][i]['weights'],atol=1.e-10,rtol=0.)
        if i%3==2:
            game(i//3,obj.randrange(3),True)
    assert n==21


def one(job: tuple) -> tuple:
    seed,mode,keys,replay = job
    dst = DIR/f'{seed}_{mode}.json'
    old = load(seed,mode,keys) if replay else None
    model = ref.Predictor('more')
    with (nullcontext() if replay else ref.env.SayuriGTPClient(
            *ref.env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as engine:
        record = rollout(seed,mode,model,engine,saved=old)
    rollout(seed,mode,saved=record,direct=True)
    if mode=='solo':
        # Replayed under the second naming convention in the same four-query class.
        replay_shifted_solo(seed,record)
    if not replay:
        require(sources()==keys,'source changed')
        with dst.with_suffix('.partial').open('x') as f:
            json.dump(dict(seed=seed,mode=mode,inputs=keys,record=record),f,
                      allow_nan=False,separators=(',',':'))
        dst.with_suffix('.partial').rename(dst)
    return seed,mode


def load(seed: int, mode: str, keys: dict) -> dict:
    obj = json.loads((DIR/f'{seed}_{mode}.json').read_bytes())
    require(obj['seed']==seed and obj['mode']==mode and obj['inputs']==keys,'invalid record')
    return obj['record']


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,7),default=5)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    keys = sources()
    DIR.mkdir(exist_ok=True)
    report = json.loads((ref.env.DATA/'crossing42_fit_more.json').read_bytes())
    require(report['inputs']==ref.scale.inputs('more'),'pretraining integrity')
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


if __name__=='__main__':
    main()
