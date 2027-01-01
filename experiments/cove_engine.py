"""E36. Five independently acting students, one shared source and disjoint exam panels."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from time import perf_counter

from experiments import pier_engine as old
from experiments.dune_engine import (
    DATA, ROOT, SayuriGTPClient, digest, discover_sayuri_paths, require,
)
from mqr.studies.cove_engine import LIVE, Student

PLAN = ROOT / 'analysis/cove_engine_plan.md'
LOCK = 'de4b4eeaef730be51d8edc2dcfca3f29f1fc77c8f9703e8ac4047d8b7aeb28ae'
OUT = DATA / 'cove_engine_games.json'
SEEDS = tuple(range(37601, 37625))
N = 280
WORKERS = 3


def manifest() -> dict:
    require(digest(PLAN) == LOCK, 'plan')
    files = [PLAN, old.OUT, ROOT / 'mqr/studies/cove_engine.py', ROOT / 'experiments/cove_engine.py']
    return {**old.manifest(), **{str(f.relative_to(ROOT)): digest(f) for f in files}}


def session(seed: int, engine, previous: dict | None) -> dict:
    """Source is played once. Further actions depend on each student's own updated model."""
    source = Student()
    paths = {}
    for mode in ('common', *LIVE):
        model = source if mode == 'common' else source.branch(mode, seed)
        first, last = (0, 7) if mode == 'common' else (14, 22)
        paths[mode] = []
        for j in range(first, last):
            cache = previous['paths'][mode][j - first] if previous else None
            paths[mode].append(old.game(seed, j, mode, model, engine, cache))
        require(model.updates == (24 if mode == 'common' else 12), 'budget')
    return dict(order=old.old.order(seed)[::2], paths=paths)


def worker(args: tuple) -> dict:
    rank, replay, exams = args
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1))
    block = {}
    with ctx as e:
        if not exams:
            for seed in SEEDS[rank::WORKERS]:
                key = str(seed)
                block[key] = session(seed, e, cache['streams'][key] if cache else None)
                print('completed', seed, flush=True)
        else:
            for i in range(rank, N, WORKERS):
                key = str(i)
                block[key] = [old.old.teacher.panel(36400 + i, d, e,
                                                    cache['tests'][key][d] if cache else None)
                              for d in range(3)]
    return block


def main(replay: bool = False) -> None:
    """Acquire once or replay without issuing fresh teacher calls."""
    require(OUT.exists() == replay, 'existing archive needs --replay')
    hashes = manifest()
    engine = [digest(p) for p in discover_sayuri_paths()]
    require(engine == json.loads(old.OUT.read_text())['engine'], 'teacher')
    clock = perf_counter()
    streams, tests = {}, {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for exams, target in ((False, streams), (True, tests)):
            for part in pool.map(worker, [(r, replay, exams) for r in range(WORKERS)]):
                target.update(part)
    require(len(streams) == len(SEEDS) and len(tests) == N and manifest() == hashes, 'cohort')
    raw = dict(inputs=hashes, engine=engine, streams=streams, tests=tests)
    if replay:
        saved = json.loads(OUT.read_text())
        saved.pop('seconds')
        require(saved == raw, 'replay')
    else:
        raw['seconds'] = perf_counter() - clock
        with OUT.open('x') as f:
            f.write(json.dumps(raw, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter() - clock)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
