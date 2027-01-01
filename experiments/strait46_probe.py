"""Additional E46 live arm. Every game and paid answer is its own."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter_ns

import numpy as np
import torch

from experiments import strait46_run as main
from mqr.studies.strait46_probe import Probe, require

DIR = main.env.DATA/'strait46_probe_games'


def sources() -> dict:
    return {**main.sources(),**main.env.lock(('analysis/strait46_probe_plan.md',
            'experiments/strait46_probe.py','mqr/studies/strait46_probe.py'))}


def load(seed: int, keys: dict) -> dict:
    data = json.loads((DIR/f'{seed}.json').read_bytes())
    require(data['seed']==seed and data['inputs']==keys,'probe inputs changed')
    return data['record']


def rollout(seed: int, model=None, engine=None, saved: dict | None=None,
            direct: bool=False, observe=None) -> dict:
    """Play a continuous course, with no access to main-arm trajectories."""
    student = Probe('switch',direct)
    raw = {**main.old.scores(),**main.words.load()}
    tasks = main.tasks(seed)
    mask = {word:-1 for word in raw}
    styles = random.Random(f'strait46/style/{seed}')
    rows,games = [],[]

    def track(phase,*args):
        if observe:
            observe(i,phase,student)
        if phase=='paid':
            routes.append(student.confidence().tolist())

    def play(index,review):
        n = len(games)
        record = saved['games'][n] if saved else None
        games.append(main.old.ref.ref.play(seed,n,index,tasks[index],styles.randrange(3),review,
                                   student,mask,model,engine,record,track))

    for i,(_,(_,key,word)) in enumerate(tasks):
        start = perf_counter_ns()
        student.begin(key,word,np.asarray(raw[word]))
        begin = perf_counter_ns()-start
        routes = [student.confidence().tolist()]
        track('begin')
        row = dict(start=student.post.tolist())
        play(i,False)
        require(student.count==8 and 2<=len(student.cards)<=4,'course timing')
        row.update(post=student.post.tolist(),paid=len(student.cards),routes=routes)
        start = perf_counter_ns()
        student.seal()
        seal = perf_counter_ns()-start
        row.update(weights=student.recall(i).tolist(),margin=float(student.read(i)[-1]))
        track('end')
        if saved:
            for k,v in row.items():
                np.testing.assert_allclose(v,saved['lessons'][i][k],atol=1.e-9,rtol=0.)
        row.update(begin_ns=begin,seal_ns=seal)
        rows.append(row)
        if i%3==2:
            play(main.REVIEW[i//3],True)
    require(len(games)==36 and len(student.blocks)==5,'incomplete probe')
    return dict(games=games,lessons=rows,checks=student.checks,worst=student.worst,
                peak=student.peak,end=student.memory())


def one(job: tuple) -> int:
    seed,keys,replay = job
    old = load(seed,keys) if replay else None
    model = main.old.Grid('more')
    with (nullcontext() if replay else main.env.SayuriGTPClient(
            *main.env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as teacher:
        record = rollout(seed,model,teacher,old)
    plain = rollout(seed,saved=record,direct=True)
    for k in ('peak','end','checks'):
        require(plain[k]==record[k],'unmatched cost')
    if not replay:
        require(keys==sources(),'changed inputs')
        path = DIR/f'{seed}.json'
        with path.with_suffix('.partial').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,record=record),f,allow_nan=False,separators=(',',':'))
        path.with_suffix('.partial').rename(path)
    return seed


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=2)
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    keys = sources()
    require(json.loads((main.env.DATA/'crossing42_fit_more.json').read_bytes())['inputs']
            ==main.old.ref.ref.scale.inputs('more'),'incorrect training')
    DIR.mkdir(exist_ok=True)
    jobs = []
    for seed in main.SEEDS:
        if args.replay or not (DIR/f'{seed}.json').exists():
            jobs.append((seed,keys,args.replay))
        else:
            load(seed,keys)
    with ProcessPoolExecutor(args.jobs) as pool:
        for done in pool.map(one,jobs):
            print(done,flush=True)


if __name__=='__main__':
    run()
