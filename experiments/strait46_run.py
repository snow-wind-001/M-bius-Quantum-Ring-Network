"""E46. Recover from unannounced meaning changes in complete 10x10 Go games."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter_ns

import numpy as np
import torch

from experiments import soundings45_fusion as old, strait46_words as words
from mqr.studies.strait46_student import MODES, Student, require

env = old.env
DIR = env.DATA/'strait46_games'
SEEDS = tuple(range(46101,46119))
REVIEW = (0,1,2,3,6,9,12,15,18)


def sources() -> dict:
    return {**old.sources(), **env.lock(('analysis/strait46_plan.md',
        'mqr/studies/strait46_student.py','experiments/strait46_run.py',
        'experiments/strait46_words.py','analysis/results/strait46_words.json',
        'experiments/soundings45_coach.py'))}


def tasks(seed: int) -> list:
    """Examiner data, never passed to the student. Sign is redrawn per course."""
    initial = old.tasks(seed)
    rng = random.Random(f'strait46/{seed}')
    names = ('青','橙','紫')
    turn = rng.choice((-1,1))
    shifts = (0,0,0,turn,0,-turn,0,0,0)
    result = []
    for i,block in enumerate((0,0,1,0,1,1,0,2,2)):
        for j in rng.sample(range(3),3):
            (time,zone,_),(_,label,cue) = initial[block*3+j]
            key = names[(names.index(label)+shifts[i])%3]
            if i==8:
                cue = words.PHRASES[(seed-SEEDS[0])%6][zone]
            result.append(((time,zone,rng.choice((-1,1))),(0,key,cue)))
    require(len({t[:2] for t,_ in result[:21]})==6 and
            len({t[:2] for t,_ in result[:24]})==9,'invalid tasks')
    return result


def rollout(seed: int, mode: str, model=None, engine=None, saved: dict | None = None,
            direct: bool = False, observe=None) -> dict:
    student = Student(mode,direct)
    raw = {**old.scores(),**words.load()}
    lessons = tasks(seed)
    mask = {word:-1 for word in raw}
    rng = random.Random(f'strait46/style/{seed}')
    games,rows = [],[]

    def watch(phase,*args):
        if observe:
            observe(i,phase,student)
        if phase=='paid':
            routes.append(student.confidence().tolist())

    def play(index,review):
        n = len(games)
        record = saved['games'][n] if saved else None
        games.append(old.ref.ref.play(seed,n,index,lessons[index],rng.randrange(3),review,
                                      student,mask,model,engine,record,watch))

    for i,(_,(_,key,word)) in enumerate(lessons):
        t0 = perf_counter_ns()
        student.begin(key,word,np.asarray(raw[word]))
        begin = perf_counter_ns()-t0
        routes = [student.confidence().tolist()]
        watch('begin')
        start = student.post.tolist()
        play(i,False)
        require(student.count==8 and 2<=len(student.cards)<=4,'invalid teaching budget')
        row = dict(start=start,post=student.post.tolist(),paid=len(student.cards),routes=routes)
        t0 = perf_counter_ns()
        student.seal()
        seal = perf_counter_ns()-t0
        row.update(weights=student.recall(i).tolist(),margin=float(student.read(i)[-1]))
        watch('end')
        if saved:
            for k,v in row.items():
                np.testing.assert_allclose(v,saved['lessons'][i][k],rtol=0.,atol=1.e-9)
        row.update(begin_ns=begin,seal_ns=seal)
        rows.append(row)
        if i%3==2:
            play(REVIEW[i//3],True)
    require(len(games)==36 and len(student.blocks)==5,'missing lesson')
    return dict(games=games,lessons=rows,checks=student.checks,worst=student.worst,
                peak=student.peak,end=student.memory())


def load(seed: int, mode: str, keys: dict) -> dict:
    record = json.loads((DIR/f'{seed}_{mode}.json').read_bytes())
    require(record['seed']==seed and record['mode']==mode and record['inputs']==keys,'changed inputs')
    return record['record']


def one(job: tuple) -> tuple:
    seed,mode,keys,replay = job
    dst = DIR/f'{seed}_{mode}.json'
    original = load(seed,mode,keys) if replay else None
    model = old.Grid('more')
    with (nullcontext() if replay else env.SayuriGTPClient(
            *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as teacher:
        record = rollout(seed,mode,model,teacher,original)
    control = rollout(seed,mode,saved=record,direct=True)
    for field in ('peak','end','checks'):
        require(control[field]==record[field], 'control budget')
    if not replay:
        require(sources()==keys,'input changed')
        with dst.with_suffix('.partial').open('x') as out:
            json.dump(dict(seed=seed,mode=mode,inputs=keys,record=record),out,
                      separators=(',',':'),allow_nan=False)
        dst.with_suffix('.partial').rename(dst)
    return seed,mode


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,10),default=4)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    keys = sources()
    require(json.loads((env.DATA/'crossing42_fit_more.json').read_bytes())['inputs']
            ==old.ref.ref.scale.inputs('more'),'training fingerprint')
    DIR.mkdir(exist_ok=True)
    jobs = []
    for seed in SEEDS:
        for mode in MODES:
            if not args.replay and (DIR/f'{seed}_{mode}.json').exists():
                load(seed,mode,keys)
            else:
                jobs.append((seed,mode,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for answer in pool.map(one,jobs):
            print(*answer,flush=True)


if __name__=='__main__':
    main()
