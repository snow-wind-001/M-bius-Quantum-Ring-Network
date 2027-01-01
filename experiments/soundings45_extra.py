"""Additional E45 training samples only. Resume complete 40-opening shards by ID."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.strait41_data import env, judge

PATH = env.DATA / 'soundings45_maps'
STARTS = tuple(range(11000, 12080, 40))


def lock() -> dict:
    """Bind the protocol, sampler, public rules, CPU teacher and weights."""
    return env.lock(('experiments/soundings45_extra.py', 'analysis/soundings45_extra.md',
                     'experiments/estuary38_board.py', 'experiments/dune_engine.py'))


def digest(items: list) -> str:
    """Hash the complete ordered contents of one shard."""
    return sha256(json.dumps(items, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def read(start: int, keys: dict) -> list:
    """Validate source and payload before returning the 120 continuation rows."""
    blob = json.loads((PATH / f'{start}.json').read_bytes())
    items = blob['items']
    env.require(start in STARTS and blob['start'] == start and blob['keys'] == keys
                and len(items) == 120 and blob['payload'] == digest(items),
                f'invalid E45 shard {start}')
    return items


def publish(path: Path, blob: dict) -> None:
    """Place a complete shard at a previously unused name, never replace an old one."""
    with NamedTemporaryFile(dir=path.parent, prefix='.collect-', delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(blob, separators=(',', ':'), allow_nan=False))
        os.link(tmp, path)
    finally:
        tmp.unlink()


def fetch(job: tuple) -> int:
    """Generate a missing shard, or check its bytes without issuing a teacher call."""
    start, keys = job
    env.require(start in STARTS, 'invalid E45 start')
    target = PATH / f'{start}.json'
    if not target.exists():
        with env.SayuriGTPClient(*env.discover_sayuri_paths(), board_size=10,
                                 threads=1, playouts=1) as engine:
            items = [row for i in range(start, start+40) for row in judge.panel(engine, i)]
        env.require(lock() == keys and len(items) == 120, 'changed generation')
        publish(target, dict(start=start, keys=keys, items=items, payload=digest(items)))
    read(start, keys)
    return start


def load() -> list:
    """Return only 3,240 additional training histories, ordered by opening then style."""
    keys = lock()
    return [row for start in STARTS for row in read(start, keys)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs', type=int, choices=range(1, 6), default=5)
    args = cli.parse_args()
    PATH.mkdir(exist_ok=True)
    inputs = lock()
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(fetch, [(s, inputs) for s in STARTS]):
            print(result, flush=True)
