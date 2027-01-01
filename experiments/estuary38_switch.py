"""E38B. Fork after six real lessons. An unannounced change and return with new preferences."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random

import numpy as np

from experiments import estuary38_run as run
from mqr.studies.estuary38_council import Council
from mqr.studies.estuary38_student import Student,require

judge,env = run.judge,run.env
DIR = env.DATA/'estuary38_switch'
ARMS = ('bank','council','solo')


def inputs() -> dict:
    return {**run.inputs(),**env.lock(('experiments/estuary38_switch.py',
             'mqr/studies/estuary38_council.py','analysis/estuary38_switch_plan.md',
             'analysis/results/estuary38_score.json'))}


def schedule(seed: int) -> list:
    """The final three lessons share the original latent axis but have fresh continuous targets."""
    tasks = judge.syllabus(seed,'switch')
    origin = random.Random(f'axisE38:{seed}').random()*np.pi
    rng = random.Random(f'tutor-return/{seed}')
    for t,_,words,_ in tasks[3:6]:
        theta = origin+np.pi*rng.randrange(2)+rng.uniform(-1,1)*np.pi/12
        tasks.append((t,words,None,np.array([np.cos(theta),np.sin(theta),rng.choice((-1.,1.))])))
    require(len(set(w for _,w,_,_ in tasks))==12,'course collision')
    return tasks


def prefix(seed: int, direct: bool=False) -> tuple:
    """Use only the first six lessons and their audit games, checking every paid decision."""
    import hashlib
    path = run.DIR/f'{seed}.json'
    keys = json.loads((env.DATA/'estuary38_score.json').read_bytes())['cases']
    require(keys[str(seed)]==hashlib.sha256(path.read_bytes()).hexdigest(),'source changed')
    log = json.loads(path.read_bytes())['arms']['bank']
    lang = env.lang.load()
    tasks = schedule(seed)
    rng = random.Random(f'court38/{seed}')
    model = Student('bank',direct)
    index = 0
    def visit(i,style,review):
        nonlocal index
        run.game(seed,index,tasks[i],style,review,model,lang,None,log['games'][index],direct)
        index += 1
    for i in range(6):
        model.begin(tasks[i][1])
        for style in rng.sample(range(3),2):
            visit(i,style,False)
        model.seal()
        if i%3==2:
            visit(i//3,rng.randrange(3),True)
    return model,rng.getstate()


class Independent(Student):
    """Freeze the source bank. Fit and recall every subsequent task independently."""
    def __init__(self, origin: Student):
        super().__init__('solo',origin.book.direct)
        self.origin = origin

    def recall(self, key: tuple) -> np.ndarray:
        return self.origin.recall(key) if key in self.origin.book.keys else super().recall(key)

    def memory(self) -> int:
        current = super().memory()+self.origin.memory()
        self.peak = max(current,self.peak)
        return current


def branch(seed: int, mode: str, start: tuple, engine=None, saved: dict | None=None,
           direct: bool=False) -> dict:
    origin,state = deepcopy(start)
    require(mode in ARMS,'mode')
    model = (Council(origin) if mode=='council' else Independent(origin) if mode=='solo' else origin)
    rng = random.Random()
    rng.setstate(state)
    lang = env.lang.load()
    tasks = schedule(seed)
    games,events = [],[]
    old = [model.recall(t[1]).tolist() for t in tasks[:6]]

    def visit(k,style,review):
        j = len(games)
        prev = saved['games'][j] if saved else None
        games.append(run.game(seed,14+j,tasks[k],style,review,model,lang,engine,prev,direct,
                              lambda *args:weights.append(model.mean().tolist())))

    for i in range(6,12):
        key = tasks[i][1]
        model.begin(key)
        weights = [model.mean().tolist()]
        for style in rng.sample(range(3),2):
            visit(i,style,False)
        decision = model.seal()
        if mode!='council':
            decision = dict(choice=mode,trained=len(weights)-1)
        accepted = model.recall(key)
        item = dict(decision=decision,paid=len(weights)-1,proposed=weights[-1],
                    recall=[model.recall(t[1]).tolist() for t in tasks[:i+1]])
        weights[-1] = accepted.tolist()
        item['path'] = weights
        if saved:
            v = saved['events'][i-6]
            require(v['decision']['choice']==decision['choice'],'decision replay')
            for k in ('recall','path','proposed'):
                np.testing.assert_allclose(item[k],v[k],atol=1.e-7,rtol=0.)
            if mode=='council':
                require(decision['route']==v['decision']['route'],'route replay')
                np.testing.assert_allclose(decision['skill'],v['decision']['skill'],atol=1.e-7,rtol=0.)
        events.append(item)
        if i%3==2:
            visit((i-6)//3,rng.randrange(3),True)
    return dict(games=games,events=events,old=old,peak=model.peak,final=model.memory())


def worker(job: tuple) -> int:
    s,lock,replay = job
    old = run.load(s,lock,DIR) if replay else None
    source = prefix(s)
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        arms = {m:branch(s,m,source,e,old[m] if old else None) for m in ARMS}
    if not replay:
        require(lock==inputs(),'inputs changed')
        with (DIR/f'{s}.json').open('x') as f:
            json.dump(dict(seed=s,inputs=lock,arms=arms),f,separators=(',',':'),allow_nan=False)
    else:
        branch(s,'council',prefix(s,True),saved=old['council'],direct=True)
    return s


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--replay',action='store_true')
    p.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    args = p.parse_args()
    DIR.mkdir(exist_ok=True)
    lock = inputs()
    jobs = []
    for seed in judge.SEEDS:
        if (DIR/f'{seed}.json').exists() and not args.replay:
            run.load(seed,lock,DIR)
        else:
            jobs.append((seed,lock,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed in pool.map(worker,jobs):
            print(seed,flush=True)
