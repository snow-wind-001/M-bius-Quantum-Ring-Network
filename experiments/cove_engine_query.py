"""Engine B. Purchase or decline external rank supervision after the chosen move."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter

import numpy as np

from experiments import cove_engine as first, harbor_engine as history, pier_engine as old
from experiments.dune_engine import (
    AT, DATA, ROOT, SayuriGTPClient, beginning, digest, discover_sayuri_paths, menu, require,
)
from mqr.studies.cove_engine import Student
from mqr.studies.cove_engine_query import Query
from mqr.studies.harbor_engine import proposal
from mqr.studies.pier_engine import inputs

PLAN = ROOT / 'analysis/cove_engine_query_plan.md'
LOCK = 'ca9656607e4af9f39ec534138acb6e37b4e025f360ac5f547c01bacc92de5c99'
DEV = DATA / 'cove_engine_query_dev.json'
CALIBRATION = '2fef6a45c22246a36e623135fc4a0a72371bf9ace4f24cd87d02a668aeebba53'
OUT = DATA / 'cove_engine_query_games.json'
SEEDS = tuple(range(37701, 37725))
LIVE = ('ask', 'reset', 'spin', 'rank8', 'half', 'random')
N = 280
WORKERS = 3


def manifest() -> dict:
    require(digest(PLAN) == LOCK and digest(DEV) == CALIBRATION, 'plan or price')
    files = [PLAN, DEV, first.OUT, ROOT / 'analysis/cove_engine_query_dev.py',
             ROOT / 'mqr/studies/cove_engine_query.py', ROOT / 'experiments/cove_engine_query.py']
    return {**first.manifest(), **{str(f.relative_to(ROOT)): digest(f) for f in files}}


def make(source: Student, seed: int, mode: str) -> tuple:
    model = source.branch('keep' if mode in ('ask', 'random', 'half') else mode, seed)
    return model, Query(model) if mode not in ('random', 'half') else None


def decide(j: int, k: int, mode: str, query: Query | None, x: np.ndarray,
           price: float, sample: set) -> tuple:
    """Only past purchases, current features, and an optional control schedule are available."""
    if not history.paid(j, k, 'full'):
        return False, None
    if mode == 'half':
        return history.paid(j, k, 'plain'), None
    if mode == 'random':
        return ((j - 14) * 4 + k // 2) in sample, None
    gain = query.score(x)
    return gain >= price, gain


def game(seed: int, j: int, mode: str, model: Student, query: Query | None, price: float,
         sample: set, engine, cache: dict | None) -> dict:
    task, domain, review = history.teacher.lesson(seed, j, history.order(seed))
    b, delay = beginning(11100000 + seed, j, None)
    r = random.Random(1114000000 + 100 * seed + j)
    visits = np.zeros(100, int)
    events = []
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            points = menu(b, random.Random(1122000000 + 1000 * seed + 10 * j + k), 16)
            views = inputs(b, delay, points)
            x, w = old.inference(model, views, task, j == 21)
            pick, margin = proposal(x, w, points)
            original = b.copy()
            b.play(points[pick])
            delay.push(points[pick])
            buy, gain = decide(j, k, mode, query, x, price, sample)
            ranks = None
            if buy or review:
                ranks = (cache['events'][k]['ranks'] if cache else
                         history.teacher.receipt(engine, original, points, task))
            step = model.learn(x, ranks) if buy else 0.
            if buy and query is not None:
                query.refresh()
            events.append(dict(choices=points, pick=pick, margin=margin, buy=buy, gain=gain,
                               ranks=ranks, step=step))
        else:
            point = history.teacher.old.filler(b, domain, r, visits)
            b.play(point)
            if point < 100:
                delay.push(point)
        require(len(b.move_history) < 425, 'length')
    require(b.move_history[-2:] == [100, 100] and len(events) == 8, 'terminal')
    return dict(j=j, domain=domain, review=review, task=task, events=events,
                history=b.move_history, score=b.score()['margin_black'])


def session(seed: int, price: float, engine, previous: dict | None) -> dict:
    source = Student()
    paths = {'common': []}
    for j in range(7):
        cache = previous['paths']['common'][j] if previous else None
        paths['common'].append(old.game(seed, j, 'common', source, engine, cache))
    require(source.updates == 24, 'source')
    cost = None
    for mode in LIVE:
        model, query = make(source, seed, mode)
        paths[mode] = []
        sample = set(random.Random(3830000 + seed).sample(range(24), cost)) if mode == 'random' else set()
        for j in range(14, 22):
            cache = previous['paths'][mode][j - 14] if previous else None
            paths[mode].append(game(seed, j, mode, model, query, price, sample, engine, cache))
        if mode == 'ask':
            cost = model.updates
        if mode == 'random':
            require(model.updates == cost, 'yoked payment')
        if mode == 'half':
            require(model.updates == 12, 'half payment')
    return dict(order=history.order(seed)[::2], paths=paths)


def worker(args: tuple) -> dict:
    rank, replay, exams, price = args
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1))
    block = {}
    with ctx as e:
        if not exams:
            for seed in SEEDS[rank::WORKERS]:
                key = str(seed)
                block[key] = session(seed, price, e, cache['streams'][key] if cache else None)
                print('completed', seed, flush=True)
        else:
            for i in range(rank, N, WORKERS):
                key = str(i)
                block[key] = [history.teacher.panel(37800 + i, d, e,
                                                   cache['tests'][key][d] if cache else None)
                              for d in range(3)]
    return block


def main(replay: bool = False) -> None:
    require(OUT.exists() == replay, 'existing archive needs --replay')
    hashes = manifest()
    price = json.loads(DEV.read_text())['price']
    engine = [digest(p) for p in discover_sayuri_paths()]
    require(engine == json.loads(first.OUT.read_text())['engine'], 'teacher')
    start = perf_counter()
    streams, tests = {}, {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for exams, target in ((False, streams), (True, tests)):
            for part in pool.map(worker, [(r, replay, exams, price) for r in range(WORKERS)]):
                target.update(part)
    require(len(streams) == len(SEEDS) and len(tests) == N and manifest() == hashes, 'cohort')
    raw = dict(inputs=hashes, engine=engine, price=price, streams=streams, tests=tests)
    if replay:
        saved = json.loads(OUT.read_text())
        saved.pop('seconds')
        require(saved == raw, 'replay')
    else:
        raw['seconds'] = perf_counter() - start
        with OUT.open('x') as f:
            f.write(json.dumps(raw, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter() - start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
