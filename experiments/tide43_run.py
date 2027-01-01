"""E43 autonomous instruction with frozen expanded spatial models. No exam access."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np
import torch

from experiments import crossing42_scale as scale
from experiments.crossing42_run import Predictor, base, env, play, tasks
from mqr.studies.tide43_student import learner, require

ARMS = ('bank','solo','vote')
SEEDS = tuple(range(43101,43119))
DIR = env.DATA/'tide43_games'


def sources() -> dict:
    files = ('analysis/tide43_plan.md','mqr/studies/crossing42_student.py',
             'experiments/crossing42_run.py','experiments/crossing42_predict.py',
             'analysis/results/crossing42_fit_more.json','experiments/strait41_alias.py',
             'mqr/studies/strait41_alias.py','mqr/studies/cove_student.py',
             'mqr/studies/crossing42_compact.py','mqr/studies/tide43_student.py',
             'experiments/tide43_run.py')
    return {**base.inputs(),**env.lock(files),**scale.inputs('more')}


def rollout(seed: int, arm: str, model=None, engine=None, saved: dict | None=None,
            observer=None) -> dict:
    student = learner(arm)
    lessons = tasks(seed)
    cues = env.lang.load()
    rng = random.Random(f'stream42/{seed}')
    rows,games = [],[]

    def observe(phase,*args):
        if observer:
            observer(i,phase,student,*args)

    def game(idx,style,review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(play(seed,n,idx,lessons[idx],style,review,student,cues,model,engine,old,observe))

    for i,(_,(_,key,_)) in enumerate(lessons):
        student.begin(key)
        observe('begin')
        for style in rng.sample(range(3),2):
            game(i,style,False)
        paid = len(student.cards)
        require(student.count==16 and 1<=paid<=8,'budget')
        post = student.post.tolist()
        student.seal()
        weights = student.recall(i)
        if saved:
            row = saved['lessons'][i]
            require(row['paid']==paid and abs(row['margin']-student.read(i)[9])<1.e-9,'bill')
            np.testing.assert_allclose(weights,row['weights'],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(post,row['post'],atol=1.e-9,rtol=0.)
        rows.append(dict(weights=weights.tolist(),post=post,paid=paid,margin=float(student.read(i)[9])))
        observe('end')
        if i%3==2:
            game(i//3,rng.randrange(3),True)
    guard = dict(checks=student.checked,clips=student.clips,ratio=student.minimum,
                 reversed=student.reversed)
    if saved:
        for k,v in guard.items():
            require(abs(saved['guard'][k]-v)<1.e-7,'constraint replay')
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory(),guard=guard)


def worker(job: tuple) -> int:
    seed,keys,replay = job
    model = Predictor('more')
    logs = base.run.load(seed,keys,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        arms = {arm:rollout(seed,arm,model,e,logs[arm] if logs else None) for arm in ARMS}
    for a,b in zip(arms['bank']['games'][:6],arms['solo']['games'][:6],strict=True):
        require(a['history']==b['history'],'different first three lessons')
        for x,y in zip(a['events'],b['events'],strict=True):
            require(all(x[k]==y[k] for k in ('x','points','ij','act','buy','bit')),'first three')
    # Exact teacher replies can only be replayed after matching the preceding actions.
    rollout(seed,'direct',saved=arms['bank'])
    if not replay:
        require(keys==sources(),'changed code')
        dest = DIR/f'{seed}.json'
        with dest.with_suffix('.partial').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,allow_nan=False,separators=(',',':'))
        dest.with_suffix('.partial').rename(dest)
    return seed


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,7),default=3)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    DIR.mkdir(exist_ok=True)
    keys = sources()
    report = json.loads((env.DATA/'crossing42_fit_more.json').read_bytes())
    require(report['inputs']==scale.inputs('more'),'pretraining integrity')
    todo = []
    for seed in SEEDS:
        if not args.replay and (DIR/f'{seed}.json').exists():
            base.run.load(seed,keys,DIR)
        else:
            todo.append((seed,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed in pool.map(worker,todo):
            print(seed,flush=True)


if __name__=='__main__':
    main()
