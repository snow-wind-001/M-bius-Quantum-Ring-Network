"""Three new coordinate worlds per student. Persist words and all confirmed commitments."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import reef_stream as prior
from mqr.studies.tidal_cost import ARMS, Pupil

ROOT, OUT = prior.study.ROOT, prior.study.OUT
FILE = OUT/'tidal_cost.json'
SEEDS = range(30601, 30633)
PAPER = 3006000
TARGET = [i for i, group in enumerate(prior.UNSEEN) for _ in group]


def inputs() -> dict:
    paths = [Path(__file__).resolve(), ROOT/'mqr/studies/tidal_cost.py',
             ROOT/'analysis/tidal_cost_plan.md', ROOT/'mqr/studies/reef_guided.py']
    return dict(prior.inputs(), **{
        str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths})


def schedule(seed: int) -> tuple:
    """Rename disjoint endpoints, preserving anonymous names and all teacher-side relations."""
    courses, other = [], []
    names = random.Random(3070000+seed).sample(range(65536), 54)
    for j in range(3):
        rows, flips, common = prior.schedule(seed+j*1000)
        nameset = dict(zip(prior.study.base.NAMES, map(str, names[18*j:18*(j+1)]), strict=True))
        current = []
        for i, r in enumerate(rows):
            item = replace(r, u=nameset[r.u], v=nameset[r.v])
            courses.append((item, i in flips, r.u not in common))
            if r.repeat < 0:
                current.append(item)
        rng = random.Random(3076000+3*seed+j)
        other.append([replace(t, text=z.text, code=(z.code//8)*8+t.code%8)
                      for t in current for z in [rng.choice([r for r in current if r.code//8 != t.code//8])]])
    return courses, other


def run(job: tuple[int, str]) -> tuple:
    seed, arm = job
    keys = prior.cues()
    tasks, other = schedule(seed)
    fresh = arm == 'fresh'
    old = [t for t, _, _ in tasks[10:18]]
    start = perf_counter()
    records, snapshots, locked, held = [], [], [], []
    s = Pupil(arm)
    probes = [keys[x] for group in prior.UNSEEN for x in group]
    train = choices = 0.
    for i, (t, surprise, separate) in enumerate(tasks):
        if arm.startswith('late_') and i < 10:
            continue
        if fresh:
            s = Pupil(arm)
        s.receipts.clear()
        tic = perf_counter()
        s.begin(t.u, t.v, keys[t.text])
        m0, trace, events = s.mask, [s.guess.best], []
        hits = sum(prior.study.game(s, t, random.Random(1000*seed+2*i+k), trace, events)
                   for k in range(2))
        choices += perf_counter()-tic
        assert s.mask & (1 << t.code)
        tic = perf_counter()
        s.finish()
        train += perf_counter()-tic
        if not fresh and s.mask.bit_count() == 1:
            locked.append(t)
        assert len(s.receipts) == s.paid == len(trace)-1
        records.append([m0, s.mask, hits, trace, list(s.receipts),
                        sha256(bytes(events)).hexdigest(), s.memory.last])
        if fresh:
            continue
        if i >= 17:
            predictions = [s.infer(c.u, c.v, keys[c.held]) for c in old]
            held.append(predictions)
        if i == 17 or i % 91 == 90:
            assert all(s.infer(c.u, c.v, keys[c.text]) == c.code for c in locked)
            snapshots.append(dict(i=i, count=dict(s.count), payload=s.payload(), path=s.memory.path,
                                  checks=len(locked), drift=s.memory.drift, known=len(s.words),
                                  probes=[int(s.memory.predict(x).argmax()) for x in probes],
                                  cross=[] if i == 17 else [
                                      [s.infer(c.u, c.v, keys[c.text]) for c in rows]
                                      for rows in other[:i//91+1]]))
    if not fresh:
        assert s.count['paid'] == sum(len(r[4]) for r in records)
    return seed, arm, dict(ledger=records, snapshots=snapshots, held=held,
                           clock=[perf_counter()-start, choices, train])


def collect(path: Path, seeds: range, paper: int, arms: tuple, runner, verify) -> None:
    h = verify()
    old = json.loads(path.read_bytes()) if path.exists() else None
    grid = prior.study.base.paper(paper)
    assert np.array_equal(grid >= .8, np.eye(32, dtype=bool))
    if old is not None:
        assert h == old['inputs'] and grid.tolist() == old['scores']
    rows = {s: {} for s in seeds}
    prior.cues()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed, arm, result in pool.map(runner, [(s, a) for s in seeds for a in arms]):
            if old is not None:
                prev = old['rows'][str(seed)][arm]
                assert prev.keys() == result.keys() and all(
                    prev[k] == result[k] for k in result if k != 'clock')
            rows[seed][arm] = result
            if arm == arms[-1]:
                if 'queue' in arms:
                    assert rows[seed][arms[0]]['ledger'] == rows[seed]['queue']['ledger']
                print(seed, flush=True)
    assert verify() == h
    if old is None:
        path.write_text(json.dumps(dict(inputs=h, scores=grid.tolist(), rows=rows),
                                   allow_nan=False, separators=(',', ':'))+'\n')
    else:
        print('Replayed all paid bits, game digests and score traces')


if __name__ == '__main__':
    collect(FILE, SEEDS, PAPER, ARMS, run, inputs)
