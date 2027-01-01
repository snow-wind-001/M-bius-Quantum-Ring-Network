"""Paired active and matched-purchase interventions on the same E32C students."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.loom_score import first
from experiments import loom_switch as c
from experiments.loom_switch import a
from mqr.studies.loom_ablate import DirectionControl, perfect, scrambled

PLAN = c.ROOT / 'analysis/loom_ablate_plan.md'
DATA = c.OUT / 'loom_ablate.npz'
META = DATA.with_suffix('.json')
WORLDS = ('related','interrupted')
ARMS = ('share','public','shuffle','public_equal','shuffle_equal','ideal')
FIELDS = ('fee','first','stable','correct','actions','failed','final_fail','warm','time')


def hashes() -> dict:
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        PLAN, Path(__file__), c.FILE, c.ROOT/'mqr/studies/loom_ablate.py')}


def receipts(lesson: dict) -> tuple:
    events = [e for g in lesson['rounds'] for e in g['steps']]
    assert len(events) == 32
    return [i for i,e in enumerate(events) if e[4]], sum(e[5] for e in events)


def evaluate(seed: int, stream: list, arm: str, reference: dict) -> tuple:
    channels = a.FEATURE['semantic']
    if arm.startswith('shuffle'):
        channels = scrambled(channels,seed)
    elif arm == 'ideal':
        channels = perfect()
    matched = arm.endswith('equal')
    agent = DirectionControl(channels,arm.startswith('public'),matched)
    metrics, records, snapshots = [], [], {}
    reviews = []
    for j,(key,target,old,_) in enumerate(stream):
        ref = reference['lessons'][j]
        times,_ = receipts(ref)
        selected = set(times) if matched else set()
        if arm == 'share':
            row = ref
            counts = [] if old else reference['prior'][len(metrics)][1:]
        else:
            assert agent.listen(key) != old
            states = [agent.w.copy()]
            games = [a.one_game(random.Random(seed*1000+2*j+i),agent,key,target,selected,
                                i*16,states,[0.,0.]) for i in range(2)]
            labels = a.EXAM @ target > 0
            correct = ((a.EXAM@np.stack(states).T > 0) == labels[:,None]).sum(0)
            row = dict(rounds=games,curve=correct.tolist())
            counts = [] if old else agent.transfer[-1][1:]
            if old:
                assert np.array_equal(agent.w,snapshots[key])
            else:
                snapshots[key] = agent.w.copy()
                if arm.startswith('public'):
                    assert counts == reference['prior'][len(metrics)][1:]
            if matched:
                assert times == receipts(row)[0]
        buys, won = receipts(row)
        curve = np.array(row['curve'])/1024.
        assert len(curve) == 1+len(buys)
        records.append(row)
        if old:
            assert not buys
            reviews.append(won)
            continue
        n = first(curve)
        metrics.append([len(buys), n, first(curve,True), row['curve'][-1], won, int(n==33),
                        int(curve[-1]<.8), *counts])
    assert len(metrics)==36 and len(reviews)==6
    if arm != 'share':
        assert len(agent.saved)==36 and agent.paid==sum(v[0] for v in metrics)
    digest = sha256(json.dumps(records, separators=(',',':')).encode()).hexdigest()
    return metrics,reviews,digest


def student(data: tuple) -> tuple:
    seed, reference = data
    results = []
    for world in WORLDS:
        stream = c.schedule(seed,world)
        results.append([evaluate(seed,stream,arm,reference[world]) for arm in ARMS])
    return results


def main() -> None:
    start = perf_counter()
    original = json.loads(c.FILE.read_bytes())
    assert original['inputs'] == c.lock()
    jobs = [(seed,{w: rec[w]['share'] for w in WORLDS})
            for seed,rec in zip(c.SEEDS,original['people'],strict=True)]
    examples = []
    with ProcessPoolExecutor(max_workers=3, initializer=a.init, initargs=c.objects()) as pool:
        for idx,item in enumerate(pool.map(student,jobs)):
            examples.append(item)
            if idx%4==3:
                print(idx+1,round(perf_counter()-start,2),flush=True)
    objects = {}
    for i,key in enumerate(('values','reviews','digest')):
        objects[key] = np.array([[[val[i] for val in arms] for arms in person]
                                 for person in examples], dtype='u2' if i<2 else 'S64')
    assert objects['values'].shape == (32,2,6,36,9)
    if DATA.exists():
        with np.load(DATA,allow_pickle=False) as z:
            for key,val in objects.items():
                np.testing.assert_array_equal(z[key],val)
    else:
        np.savez_compressed(DATA,**objects)
    info = dict(inputs=hashes(), digest=sha256(DATA.read_bytes()).hexdigest(),
                worlds=list(WORLDS), arms=list(ARMS), columns=list(FIELDS), seeds=list(c.SEEDS))
    if META.exists():
        assert json.loads(META.read_bytes()) == info
    else:
        with META.open('x') as f:
            json.dump(info,f,indent=2)
    print('Verified',objects['values'].shape,perf_counter()-start)


if __name__ == '__main__':
    main()
