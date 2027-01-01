"""E43B. Stable language vs unannounced remapping, using the exact same underlying tasks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np
import torch

from experiments import tide43_run as ref
from mqr.studies.tide43_mixture import Recall, actor, require

SEEDS = ref.SEEDS
DIR = ref.env.DATA/'tide43_switch_games'
NAMES = ('青','橙','紫')
ARMS = ('stable','latest','fixed','bank','no_old')


def sources() -> dict:
    return {**ref.sources(),**ref.env.lock(('analysis/tide43_switch_plan.md',
            'mqr/studies/tide43_mixture.py','experiments/tide43_switch.py'))}


def tasks(seed: int, shift: bool=True) -> list:
    change = random.Random(f'tide43/{seed}').choice((-1,1))
    out = []
    for i,(truth,(axis,label,cue)) in enumerate(ref.tasks(seed)):
        if shift and 3<=i<6:
            label = NAMES[(NAMES.index(label)+change)%3]
        out.append((truth,(axis,label,cue)))
    return out


def rollout(seed: int, mode: str, model=None, engine=None, saved: dict | None=None,
            observer=None, direct: bool=False) -> dict:
    student = actor('bank' if mode=='stable' else mode,direct)
    lessons = tasks(seed,mode!='stable')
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
        if isinstance(student,Recall):
            extra['start'] = student.credit.tolist()
        observe('begin')
        for style in rng.sample(range(3),2):
            game(i,style,False)
        paid = len(student.cards)
        require(student.count==16 and 1<=paid<=8,'bill')
        post = student.post.tolist()
        if isinstance(student,Recall):
            extra.update(loss=student.loss,experts=student.stream_loss.tolist(),end=student.credit.tolist())
            mass = np.array(extra['start'])*np.exp(-student.stream_loss)
            require(abs(student.loss+np.log(mass.sum()))<1.e-9,'predictive loss')
        student.seal()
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
            # A's unchanged solo archive does not use the hypothetical half mixture.
            if not (k=='reversed' and mode=='solo'):
                require(abs(saved['guard'][k]-v)<1.e-7,'protection')
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory(),guard=guard)


def one(job: tuple) -> tuple:
    seed,mode,keys,replay = job
    dst = DIR/f'{seed}_{mode}.json'
    old = load(seed,mode,keys) if replay else None
    model = ref.Predictor('more')
    with (nullcontext() if replay else ref.env.SayuriGTPClient(
            *ref.env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as engine:
        record = rollout(seed,mode,model,engine,saved=old)
    rollout(seed,mode,saved=record,direct=True)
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
