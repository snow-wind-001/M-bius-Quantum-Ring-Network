"""Post-run deployment costs on cached text scores. Includes routing, sealing and legal play."""
from __future__ import annotations

import json
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np

from experiments.loom_study import menu, prefix, raw
from experiments.loom_switch import FILE, SEEDS, objects, schedule
from mqr.studies.loom_filter import OrthogonalDelay
from mqr.studies.loom_words import LAGS
from mqr.studies.loom_switch import Tracking

PATH = FILE.with_name('loom_cost.json')


def measure(seed: int, mode: str, scores: np.ndarray, w: np.ndarray, expected: dict) -> dict:
    s = Tracking(scores, mode)
    samples = {k:[] for k in ('route', 'decision', 'update', 'skip', 'step')}
    pk = 0
    actions = []
    tasks = schedule(seed,'interrupted')
    start = perf_counter_ns()
    for j,(key,truth,_,_) in enumerate(tasks):
        t = perf_counter_ns()
        s.listen(key)
        samples['route'].append(perf_counter_ns()-t)
        size = sum(v.nbytes for v in s.saved.values())+sum(a.factor.nbytes for a in s.axes.values())
        if s.live:
            size += sum(v.m.nbytes+v.L.nbytes for v in s.live)
        pk = max(pk,size)
        for game in range(2):
            rng = random.Random(seed*1000+2*j+game)
            b = prefix(rng)
            ring = OrthogonalDelay(mode=='queue')
            for p in b.move_history:
                ring.push(p)
            for _ in range(16):
                before = perf_counter_ns()
                points = menu(b,rng,2)
                t = perf_counter_ns()
                x = raw(b,points,ring.query(LAGS))@w
                i, buy, _ = s.propose(key,x)
                samples['decision'].append(perf_counter_ns()-t)
                b.play(points[i])
                ring.push(points[i])
                white = menu(b,rng,1)[0]
                b.play(white)
                ring.push(white)
                correct = bool((truth@x>0.)==i) if buy else None
                t = perf_counter_ns()
                s.settle(correct)
                samples['update' if buy else 'skip'].append(perf_counter_ns()-t)
                samples['step'].append(perf_counter_ns()-before)
                actions.append([*points,i,white,int(buy)])
            b.play(100)
            b.play(100)
    total = perf_counter_ns()-start
    assert actions == [p[:5] for row in expected['lessons'] for g in row['rounds'] for p in g['steps']]
    return dict(elapsed_ms=total/1.e6, peak_arrays=pk, paid=s.paid, **samples)


def main() -> None:
    features, matrix, _ = objects()
    scores = features['semantic']
    people = json.loads(FILE.read_bytes())['people']
    out = {}
    for mode in ('share','queue','reset'):
        terms = [measure(seed,mode,scores,matrix,row['interrupted'][mode])
                 for seed,row in zip(SEEDS,people,strict=True)]
        item = dict(elapsed_ms=np.mean([z['elapsed_ms'] for z in terms]),
                    max_arrays=max(z['peak_arrays'] for z in terms),paid=sum(z['paid'] for z in terms))
        for key in ('route','decision','update','skip','step'):
            durations = np.concatenate([z[key] for z in terms])/1.e3
            item[key+'_us'] = np.percentile(durations,[50,95]).tolist()
        out[mode] = item
    if PATH.exists():
        old = json.loads(PATH.read_bytes())
        for mode,row in out.items():
            for key in ('max_arrays','paid'):
                assert old[mode][key]==row[key]
    else:
        PATH.write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out)


if __name__=='__main__':
    main()
