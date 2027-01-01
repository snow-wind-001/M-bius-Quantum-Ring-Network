"""E31. Purchase ordinal feedback only after making a real move on the board."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter

import numpy as np

from experiments.dune_engine import (
    AT, DATA, LANGUAGE, ROOT, TEXT, TEXTFILE, SayuriGTPClient, auto_move, beginning,
    digest, discover_sayuri_paths, menu, require,
)
from mqr.studies.arc_engine import WIDTH, Ranker, features, rank_receipt
from mqr.studies.tidal_engine import public

PLAN = ROOT / 'analysis/arc_engine_plan.md'
LOCK = 'fb2ff5582fd45705ce9080e1559d5fa4ccc73830e9617ef5c35848a38993d47d'
OUT = DATA / 'arc_engine_games.json'
SEEDS = tuple(range(31701, 31713))
N = 384
BLOCK = 48
DOMAINS = ('R', 'H')


def inputs() -> dict:
    require(digest(PLAN) == LOCK and digest(TEXTFILE) == LANGUAGE, 'changed plan')
    files = [PLAN, TEXTFILE, ROOT / 'experiments/arc_engine.py',
             ROOT / 'experiments/dune_engine.py', ROOT / 'experiments/fjord_engine_continue.py',
             ROOT / 'experiments/shoal_engine.py', ROOT / 'experiments/keel_play.py',
             ROOT / 'mqr/studies/arc_engine.py', ROOT / 'mqr/studies/tidal_engine.py',
             ROOT / 'mqr/studies/reef_engine.py', ROOT / 'mqr/sayuri.py']
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def distributed(b, domain: int, r: random.Random, visits: np.ndarray) -> int:
    """Outside decision turns the two styles use random and heuristic fillers."""
    if domain == 0 and len(b.move_history) < AT[-1]:
        return menu(b, r, 1)[0]
    point = auto_move(b, visits, None)
    require(point != 100 or len(b.move_history) > AT[-1], 'early pass')
    if point != 100:
        visits[point] += 1
    return point


def grade(engine, original, choices: list, previous: dict | None) -> list:
    """Teacher values for this menu only. Never passed to Ranker.learn."""
    if previous is not None:
        return previous['p']
    p = engine.raw_policy(original)
    return [float(p[a]) for a in choices]


def game(seed: int, j: int, domain: int, student: Ranker, keys: dict, engine,
         previous: dict | None) -> dict:
    b, delay = beginning(4100000 + seed, j, None)
    fills = random.Random(720000000 + 100 * seed + j)
    visits = np.zeros(100, int)
    events = []
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            code = keys[TEXT[0][k % 2]]['code']
            require(code == 0, 'unknown instruction')
            choices = menu(b, random.Random(817000000 + 1000 * seed + 10 * j + k), WIDTH)
            x = features(public(b, delay, choices[:2])[0][choices])
            pick, score = student.propose(x, choices)
            buy = j < 12
            original = b.copy()
            point = choices[pick]
            b.play(point)
            delay.push(point)
            p = grade(engine, original, choices, previous['events'][k] if previous else None)
            step = student.learn(x, rank_receipt(p)) if buy else 0.
            events.append(dict(choices=choices, code=code, buy=buy, pick=pick, score=score,
                               p=p, step=step))
        else:
            point = distributed(b, domain, fills, visits)
            b.play(point)
            if point < 100:
                delay.push(point)
        require(len(b.move_history) < 425, 'long game')
    require(len(events) == 8 and b.move_history[-2:] == [100, 100], 'unfinished')
    return dict(history=b.move_history, domain=domain, events=events, score=b.score()['margin_black'])


def session(seed: int, keys: dict, engine, prev: dict | None) -> dict:
    source = (seed - SEEDS[0]) % 2
    games = {}
    for arm, start, stop in (('main', 0, 13), ('fresh', 6, 12)):
        model = Ranker()
        games[arm] = []
        for j in range(start, stop):
            if j == 6:
                model.switch()
            domain = 1-source if 6 <= j < 12 else source
            old = prev['games'][arm][j-start] if prev else None
            games[arm].append(game(seed, j, domain, model, keys, engine, old))
    return dict(source=source, games=games)


def panel(j: int, domain: int, engine, previous: dict | None) -> dict:
    """Random earlier decisions, with a common eight-move start for each pair."""
    b, _ = beginning(5200000 + j, 0, None)
    visits = np.zeros(100, int)
    r = random.Random(912100000 + j)
    for t in range(8, AT[1+j % 7]):
        if t in AT:
            point = menu(b, random.Random(912200000 + 100*j + t), 1)[0]
        else:
            point = distributed(b, domain, r, visits)
        b.play(point)
    choices = menu(b, random.Random(912300000 + j), WIDTH)
    p = grade(engine, b, choices, previous)
    return dict(history=b.move_history, choices=choices, p=p)


def worker(args: tuple) -> tuple:
    rank, replay = args
    keys = json.loads(TEXTFILE.read_text())['keys']
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1))
    streams, tests = {}, {}
    with ctx as engine:
        for seed in SEEDS[rank::2]:
            k = str(seed)
            streams[k] = session(seed, keys, engine, cache['streams'][k] if replay else None)
            print('finished', seed, flush=True)
        for index in range(rank, N, 2):
            k = str(index)
            tests[k] = [panel(index, d, engine, cache['tests'][k][d] if replay else None)
                        for d in range(2)]
    return streams, tests


def main(replay: bool = False) -> None:
    require(OUT.exists() == replay, 'existing archive requires --replay')
    manifest = inputs()
    engine = [digest(p) for p in discover_sayuri_paths()]
    require(engine == json.loads((DATA/'tidal_engine_games.json').read_text())['engine'],
            'changed teacher')
    start = perf_counter()
    streams, tests = {}, {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block, bank in pool.map(worker, [(i, replay) for i in range(2)]):
            streams.update(block)
            tests.update(bank)
    require(inputs() == manifest and len(streams) == len(SEEDS) and len(tests) == N, 'cohort')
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
