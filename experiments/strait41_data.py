"""Acquire dense pretraining records separately from blind E41 exams."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from experiments.inlet40_support import env, judge, load as parent, TRAIN, HOLD

PATH = env.DATA / 'strait41_maps'
STARTS = {'train': tuple(range(2400, 3360, 40)), 'exam': (3600, 3640, 3680)}


def lock() -> dict:
    return env.lock(('experiments/strait41_data.py', 'analysis/strait41_data.md',
                     'experiments/estuary38_board.py', 'experiments/shoal_engine.py',
                     'experiments/inlet40_support.py'))


def read(start: int, keys: dict) -> list:
    blob = json.loads((PATH / f'{start}.json').read_bytes())
    env.require(blob['start'] == start and blob['keys'] == keys and len(blob['items']) == 120,
                'invalid E41 records')
    return blob['items']


def fetch(job: tuple) -> int:
    start, keys = job
    target = PATH / f'{start}.json'
    if not target.exists():
        with env.SayuriGTPClient(*env.discover_sayuri_paths(), board_size=10, threads=1,
                                 playouts=1) as engine:
            items = [item for i in range(start, start+40) for item in judge.panel(engine, i)]
        env.require(lock() == keys, 'changed E41 dependencies')
        with target.open('x') as out:
            json.dump(dict(start=start, keys=keys, items=items), out, separators=(',', ':'))
    read(start, keys)
    return start


def load(part: str) -> list:
    """Return records of a single split, with parent data only in train and dev."""
    if part == 'dev':
        return parent(HOLD)
    keys = lock()
    rows = parent(TRAIN) if part == 'train' else []
    return rows + [row for i in STARTS[part] for row in read(i, keys)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('part', choices=list(STARTS))
    cli.add_argument('--jobs', type=int, choices=range(1, 7), default=4)
    args = cli.parse_args()
    PATH.mkdir(exist_ok=True)
    inputs = lock()
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(fetch, [(start, inputs) for start in STARTS[args.part]]):
            print(result, flush=True)
