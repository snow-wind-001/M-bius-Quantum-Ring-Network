"""E38. Hidden regional priorities plus live ownership. Only the judge sees either component."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random

import numpy as np

from experiments import berth_board as env
from mqr.studies.berth_student import DIAG
from mqr.studies.harbor_engine import AVERAGE

SEEDS = tuple(range(38101,38119))
N = 120
BANK = env.DATA/'estuary38_exam'
P = np.arange(100)
XY = np.stack((P%10,P//10),axis=1)/4.5-1.
FILTERS = np.stack((np.eye(100),AVERAGE,DIAG))


def lock() -> dict:
    return env.lock(('experiments/estuary38_board.py','analysis/estuary38_plan.md',
                     'mqr/studies/harbor_engine.py','mqr/studies/berth_student.py',
                     'mqr/studies/buoyant_engine.py','mqr/studies/cove_student.py'))


def syllabus(seed: int, shift: str='stable') -> list:
    """Teacher only. The learner receives two strings and no seed, location, or course index."""
    rng = random.Random(f'axisE38:{seed}')
    origin = rng.random()*np.pi
    result = []
    for i,(q,words,other) in enumerate(env.curriculum(seed)):
        center = origin
        if shift=='switch' and i>=6:
            center += np.pi/2
        if shift=='independent':
            center = random.Random(f'other-axis:{seed}/{i}').random()*np.pi
        a = center + np.pi*rng.randrange(2) + rng.uniform(-1.,1.)*np.pi/12
        sign = rng.choice((-1.,1.))
        result.append((q,words,other,np.array([np.cos(a),np.sin(a),sign])))
    return result


def read(engine, history: list, lag: int) -> np.ndarray:
    b = env.restore(history[:len(history)-4*lag])
    engine.sync_board(b)
    return env.prism_engine.channels(engine.command('sayuri-raw_nn'))[1]


def grade(engine, history: list, task: tuple, pair: list) -> int:
    (lag,view),_,_,coeff = task
    raw = read(engine,history,lag)
    u = XY[pair] @ coeff[:2]+.9*coeff[2]*(FILTERS[view,pair] @ raw)/1.e6
    return int(u[1]>u[0] or (u[0]==u[1] and pair[1]<pair[0]))


def panel(engine, i: int) -> list:
    out = []
    for style in range(3):
        b,_ = env.beginning(16000000+i,0,None)
        rng = random.Random(600000000+3*i+style)
        visits = np.zeros(100,int)
        while len(b.move_history)<env.TIMES[i%8]:
            b.play(env.prism_engine.old.filler(b,style,rng,visits))
        pts = env.menu(b,rng,16)
        out.append(dict(history=b.move_history,points=pts,
                        ownership=[read(engine,b.move_history,t).tolist() for t in range(3)]))
    return out


def collect(job: tuple) -> int:
    path,worker,keys = job
    with env.SayuriGTPClient(*env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1) as engine:
        panels = {i:panel(engine,i) for i in range(worker,N,2)}
    env.require(lock()==keys,'exam inputs changed')
    with path.open('x') as f:
        json.dump(dict(inputs=keys,panels=panels),f,separators=(',',':'))
    return worker


def load() -> list:
    records = {}
    keys = lock()
    for p in sorted(BANK.glob('*.json')):
        d = json.loads(p.read_bytes())
        env.require(d['inputs']==keys,'exam inputs')
        for k,panels in d['panels'].items():
            env.require(len(panels)==3 and int(k) not in records,'exam index')
            records[int(k)] = panels
    env.require(len(records)==N,'exam count')
    return [r for i in range(N) for r in records[i]]


if __name__=='__main__':
    BANK.mkdir(exist_ok=True)
    paths = [BANK/f'{i}.json' for i in range(2)]
    jobs = [(p,i,lock()) for i,p in enumerate(paths) if not p.exists()]
    if jobs:
        with ProcessPoolExecutor(2) as pool:
            print(list(pool.map(collect,jobs)))
    print(len(load()))
