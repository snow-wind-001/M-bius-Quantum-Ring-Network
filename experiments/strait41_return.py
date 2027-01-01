"""E41D. Unannounced changes to personal shorthand through paid comparisons on fresh legal positions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np

from experiments import inlet40_change as base
from experiments import strait41_alias as parent
from mqr.studies.strait41_return import ARMS, Reader, require

env, game = base.env, parent.game
SEEDS = tuple(range(41201,41219))
DIR = env.DATA/'strait41_return_games'


def sources() -> dict:
    return {**parent.sources(), **env.lock(('analysis/strait41_return_plan.md',
        'mqr/studies/strait41_return.py','experiments/strait41_return.py'))}


def tasks(seed: int) -> list:
    """Only the generator changes the mapping. Actors receive no mapping indicator."""
    rows = parent.tasks(seed)
    names = ('青','橙','紫')
    step = random.Random(f'reassign/{seed}').choice((-1,1))
    out = []
    for k,(q,(axis,key,word)) in enumerate(rows):
        nick = names[(names.index(key)+step)%3] if 3<=k<6 else key
        out.append((q,(axis,nick,word)))
    return out


def rollout(seed: int, mode: str, engine=None, saved: dict | None = None,
            direct: bool = False, observer=None) -> dict:
    student = Reader(mode,direct)
    lessons = tasks(seed)
    text = env.lang.load()
    rng = random.Random(f'return41/{seed}')
    rows,games = [],[]

    def observe(phase,*args):
        if observer:
            observer(i,phase,student,*args)

    def play(k,style,review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(game(seed,n,k,lessons[k],style,review,student,text,engine,old,observe))

    for i,(_,(_,label,_)) in enumerate(lessons):
        student.begin(label)
        observe('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        paid = len(student.cards)
        require(student.count==16 and 1<=paid<=8,'budget')
        student.seal()
        weights = student.recall(i)
        row = dict(paid=paid,weights=weights.tolist(),margin=float(student.read(i)[6]))
        if saved:
            other = saved['lessons'][i]
            require(paid==other['paid'] and abs(row['margin']-other['margin'])<1.e-9,'ledger')
            np.testing.assert_allclose(weights,other['weights'],atol=1.e-9,rtol=0.)
        rows.append(row)
        observe('end')
        if i%3==2:
            play(i//3,rng.randrange(3),True)
    checks = dict(checks=student.checked,clips=student.clips,ratio=student.min_ratio)
    if saved:
        require(checks['checks']==saved['guard']['checks'] and checks['clips']==saved['guard']['clips']
                and abs(checks['ratio']-saved['guard']['ratio'])<1.e-7,'constraint replay')
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory(),guard=checks)


def worker(job: tuple) -> int:
    seed,keys,replay = job
    logs = base.run.load(seed,keys,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        arms = {a:rollout(seed,a,e,logs[a] if logs else None) for a in ARMS}
    for arm in ARMS[1:]:
        for a,b in zip(arms['bank']['games'][:6],arms[arm]['games'][:6],strict=True):
            require(a['history']==b['history'],'different unseen nickname behavior')
            for x,y in zip(a['events'],b['events'],strict=True):
                require(all(x[k]==y[k] for k in ('points','ij','act','buy','bit')),'first encounter')
    if not replay:
        require(keys==sources(),'changed code')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,allow_nan=False,separators=(',',':'))
    return seed


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,7),default=5)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    keys = sources()
    DIR.mkdir(exist_ok=True)
    todo = []
    for seed in SEEDS:
        if not args.replay and (DIR/f'{seed}.json').exists():
            base.run.load(seed,keys,DIR)
        else:
            todo.append((seed,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for s in pool.map(worker,todo):
            print(s,flush=True)
