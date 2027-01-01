"""Repair the E29 independent head by never reusing shared anchor candidates."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from time import perf_counter

import numpy as np

from experiments import reef_engine as sim
from experiments.reef_engine_dev import training
from mqr.studies.reef_engine import prior, require
from mqr.studies.reef_engine_online import DAMP, Online, seed_state

PLAN = sim.ROOT / 'analysis/reef_engine_reset_plan.md'
LOCK = 'de1d0bb5988b1bb61cffe15c6c4990889a3aab9d546947b4c2f69a65fc1e9a3e'
OUT = sim.DATA / 'reef_engine_reset_games.json'


def branch(seed: int, engine, state: tuple, keys: dict, source_row: dict,
           replay: dict | None) -> dict:
    s, schedule = sim.curriculum(seed)
    student = Online('split', state, s)
    carry = None
    for i, orig in enumerate(source_row['games']['common']):
        row = sim.game(seed, i, carry, schedule, keys, student, None, orig)
        require(row == orig, 'common path')
        carry = row['history'][sim.AT[0]]
    old = student.w.copy()
    student.switch()
    require(np.array_equal(old, student.old) and np.array_equal(student.w, prior(len(old)))
            and np.array_equal(student.p, np.eye(len(old)) / DAMP)
            and not student.examples and not len(student.targets) and student.anchors is None,
            'not independent')
    games = []
    for i in range(6, 13):
        previous = replay['games'][i-6] if replay else None
        row = sim.game(seed, i, carry, schedule, keys, student, engine, previous)
        carry = row['history'][sim.AT[0]]
        games.append(row)
    require(np.array_equal(old, student.old) and student.checks == 0, 'old head changed')
    return dict(games=games, summary=dict(fees=student.buys, drift=student.drift,
                                         peak=student.peak, final=student.size(),
                                         checks=student.checks, targets=student.targets.tolist()))


def worker(args: tuple) -> dict:
    rank, states, replay = args
    keys = json.loads(sim.TEXTFILE.read_text())['keys']
    rows = json.loads(sim.OUT.read_text())['streams']
    saved = json.loads(OUT.read_text())['streams'] if replay else {}
    ctx = (nullcontext() if replay else sim.SayuriGTPClient(*sim.discover_sayuri_paths(),
                                                            board_size=10, threads=1, playouts=1))
    answers = {}
    with ctx as e:
        for seed in sim.SEEDS[rank::2]:
            k = str(seed)
            row = rows[k]
            answers[k] = branch(seed, e, states[row['source']], keys, row, saved.get(k))
            print('independent', seed, flush=True)
    return answers


def main(replay: bool = False) -> None:
    start = perf_counter()
    require(sim.digest(PLAN) == LOCK and OUT.exists() == replay, 'check plan or --replay')
    source = json.loads(sim.OUT.read_text())
    require(source['inputs'] == sim.locked() and
            source['engine'] == [sim.digest(p) for p in sim.discover_sayuri_paths()], 'input')
    states = [seed_state(r, f) for f, r in enumerate(training()[0])]
    answers = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for batch in pool.map(worker, [(rank, states, replay) for rank in (0, 1)]):
            answers.update(batch)
    result = dict(archive=sim.digest(sim.OUT), plan=LOCK, engine=source['engine'], streams=answers)
    if replay:
        old = json.loads(OUT.read_text())
        old.pop('elapsed')
        require(result == old, 'replay mismatch')
    else:
        result['elapsed'] = perf_counter() - start
        with OUT.open('x') as handle:
            handle.write(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter() - start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)

