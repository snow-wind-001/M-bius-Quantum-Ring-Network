"""A paired prequential trial on actual Go actions, with no test answers sent to students."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import loom_study as a
from experiments import loom_switch as c
from mqr.studies.loom_switch import Tracking
from mqr.studies.prism_model import Evidence

SEEDS = tuple(range(33101,33113))
MODES = ('evidence','share','reset','public','neutral','force')
WORLDS = ('stable','break')
FILE = a.OUT/'prism_dev.npz'


def inputs(*paths) -> dict:
    paths = (Path(__file__), 'analysis/prism_plan.md', 'mqr/studies/prism_model.py', *paths)
    digest = {}
    for p in paths:
        f = (a.ROOT/p).resolve()
        digest[str(f.relative_to(a.ROOT))] = sha256(f.read_bytes()).hexdigest()
    return {**c.lock(), **digest}


def periods(seed: int, world: str) -> np.ndarray:
    """Only the generator and evaluator, never the controller, use the hidden disruption mask."""
    blocked = np.zeros(36, dtype=bool)
    if world == 'break':
        r = random.Random(331000+seed)
        for start in (r.randint(7,10),r.randint(21,24)):
            blocked[start:start+r.randint(4,7)] = True
    elif world == 'independent':
        blocked[:] = True
    elif world != 'stable':
        raise ValueError('Unknown environment')
    return blocked


def schedule(seed: int, world: str) -> list:
    mask = periods(seed,world)
    chosen, history = {}, []
    stable, alt = c.schedule(seed,'related'), a.schedule(seed,'unrelated')
    for (key, u, old, _), (_, v, _, _) in zip(stable,alt,strict=True):
        if not old:
            chosen[key] = v if mask[len(chosen)] else u
        history.append((key, chosen[key], old))
    return history


def learner(channels, mode: str):
    if mode in ('share','reset','sensor'):
        return Tracking(channels,mode)
    return Evidence(channels,mode)


def init(channels, matrix, exam, modes, worlds, factory, layout) -> None:
    global ARMS, ENVS, MAKE, LAYOUT
    ARMS, ENVS, MAKE, LAYOUT = modes, worlds, factory, layout
    a.init(dict(semantic=channels), matrix, exam)


def roll(seed: int, tasks: list, mode: str, reference: dict | None) -> dict:
    start = perf_counter()
    s = MAKE(a.FEATURE['semantic'],mode)
    # Arrays have one row per lesson. Empty assessment cells are -1.
    h = len(tasks)
    curve = np.full((h,33), -1, dtype=np.int16)
    moves = np.empty((h,2,16,6), np.uint8)
    turns = np.zeros((h,32))
    readout = np.zeros((h,12))
    gate = np.zeros((h,2))
    memory = np.zeros(h, np.int32)
    losses = np.full((h,6), np.nan)
    clock = [0.,0.]
    saved = {}
    for j,(key,w,review) in enumerate(tasks):
        opened = s.listen(key)
        assert opened != review
        states = [s.w.copy()]
        gate[j,0] = s.weight
        mask = set()
        if mode == 'matched':
            quota = int(reference['moves'][j,:,:,-2].sum())
            mask = set(random.Random(seed*100+j).sample(range(32),quota))
        for i in range(2):
            game = a.one_game(random.Random(seed*1000+2*j+i),s,key,w,mask,i*16,states,clock)
            data = np.asarray(game['steps'])
            moves[j,i] = data[:,:6]
            turns[j,16*i:16*i+16] = data[:,6]
        readout[j] = s.w
        gate[j,1] = s.weight
        if review:
            assert len(states)==1 and np.array_equal(s.w,saved[key])
        else:
            if mode=='matched':
                assert len(states)==1+len(mask)
            saved[key] = s.w.copy()
            if len(s.loss)==6:
                losses[j] = s.loss
        assert all(np.array_equal(sig,s.saved[k]) for k,sig in saved.items() if k!=key)
        # A passive evaluator scores after both games, including the no-feedback start.
        gold = a.EXAM @ w>0.
        curve[j,:len(states)] = ((a.EXAM @ np.stack(states).T>0.)==gold[:,None]).sum(0)
        memory[j] = len(s.axes)
    assert s.paid==moves[:,:,:,-2].sum() and len(saved)==36
    return dict(curve=curve, moves=moves, turns=turns, w=readout, gate=gate,
                axes=memory, loss=losses, elapsed=np.array([*clock,perf_counter()-start]))


def run(seed: int) -> dict:
    d = {}
    for world in ENVS:
        tasks = LAYOUT(seed,world)
        first = None
        for mode in ARMS:
            row = roll(seed,tasks,mode,first)
            if first is None:
                first = row
            if mode=='queue':
                for k in ('moves','curve'):
                    np.testing.assert_array_equal(first[k],row[k])
                for k in ('w','gate'):
                    np.testing.assert_allclose(first[k],row[k],rtol=0,atol=1.e-9)
            d.update({world+'_'+mode+'_'+k:v for k,v in row.items()})
    return d


def trial(path: Path, seeds: tuple, arms: tuple, worlds: tuple, exam_seed: int, channels,
          locks: dict, factory=learner, layout=schedule, workers: int = 3) -> None:
    tic = perf_counter()
    matrix,_ = a.build()
    test = a.panel(exam_seed,1024)@matrix
    args = (channels,matrix,test,arms,worlds,factory,layout)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=args) as pool:
        people = []
        for j,row in enumerate(pool.map(run,seeds)):
            people.append(row)
            if j%4==3:
                print(path.name, j+1, round(perf_counter()-tic,2), flush=True)
    out = {k:np.stack([r[k] for r in people]) for k in people[0]}
    out.update(seeds=seeds, modes=arms, worlds=worlds, exam=exam_seed,
               channels=channels, inputs=json.dumps(locks,sort_keys=True))
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            assert set(old)==set(out)
            for k,v in out.items():
                if not k.endswith('_elapsed'):
                    np.testing.assert_array_equal(old[k],v,err_msg=k)
    else:
        with path.open('xb') as fp:
            np.savez_compressed(fp,**out)


if __name__=='__main__':
    trial(FILE, SEEDS, MODES, WORLDS, 330021, c.load(), inputs())
