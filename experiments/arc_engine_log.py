"""E31 independent second cohort. New games and new held-out boards."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from time import perf_counter

from experiments import arc_engine as sim
from experiments.dune_engine import DATA, ROOT, SayuriGTPClient, TEXTFILE, digest, discover_sayuri_paths, require
from mqr.studies.arc_engine_log import LogRanker

PLAN = ROOT/'analysis/arc_engine_log_plan.md'
LOCK = 'a884c578a01bf01976dfab0eefe0935137bf3b5e2afd8932aa839a297b83f898'
OUT = DATA/'arc_engine_log_games.json'
SEEDS = tuple(range(31801,31813))


def inputs() -> dict:
    require(digest(PLAN) == LOCK, 'changed plan')
    files = [PLAN, sim.OUT, DATA/'tidal_engine_games.json', ROOT/'experiments/arc_engine_log.py',
             ROOT/'mqr/studies/arc_engine_log.py']
    return {**sim.inputs(), **{str(f.relative_to(ROOT)):digest(f) for f in files}}


def session(seed: int, keys: dict, engine, previous: dict | None) -> dict:
    source = (seed-SEEDS[0]) % 2
    games = {}
    for arm, start, stop in (('main', 0, 13), ('fresh', 6, 12)):
        model = LogRanker()
        games[arm] = []
        for j in range(start, stop):
            if j == 6:
                model.switch()
            domain = 1-source if 6 <= j < 12 else source
            old = previous['games'][arm][j-start] if previous else None
            games[arm].append(sim.game(seed, j, domain, model, keys, engine, old))
    return dict(source=source, games=games)


def worker(args: tuple) -> tuple:
    rank, replay = args
    keys = json.loads(TEXTFILE.read_text())['keys']
    previous = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1))
    streams, tests = {}, {}
    with ctx as engine:
        for seed in SEEDS[rank::2]:
            k = str(seed)
            streams[k] = session(seed, keys, engine, previous['streams'][k] if replay else None)
            print('finished', seed, flush=True)
        for j in range(rank, sim.N, 2):
            k = str(j)
            tests[k] = [sim.panel(12500+j, d, engine, previous['tests'][k][d] if replay else None)
                        for d in range(2)]
    return streams, tests


def main(replay: bool = False) -> None:
    require(OUT.exists() == replay, 'existing archive requires --replay')
    manifest = inputs()
    engine = [digest(p) for p in discover_sayuri_paths()]
    require(engine == json.loads(sim.OUT.read_text())['engine'], 'teacher')
    start = perf_counter()
    streams, tests = {}, {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block, bank in pool.map(worker, [(i,replay) for i in range(2)]):
            streams.update(block)
            tests.update(bank)
    require(inputs() == manifest and len(streams) == len(SEEDS) and len(tests) == sim.N, 'cohort')
    raw = dict(inputs=manifest, engine=engine, streams=streams, tests=tests)
    if replay:
        orig = json.loads(OUT.read_text())
        orig.pop('seconds')
        require(raw == orig, 'replay mismatch')
    else:
        raw.update(seconds=perf_counter()-start)
        with OUT.open('x') as f:
            f.write(json.dumps(raw, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter()-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
