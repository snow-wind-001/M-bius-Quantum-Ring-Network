"""E30. Prospective paid Sayuri student, independent head and depth-paired exams."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter

import numpy as np

from experiments.dune_engine import (
    AT, DATA, LANGUAGE, ROOT, TEXT, TEXTFILE, SayuriGTPClient, answer, auto_move, beginning,
    digest, discover_sayuri_paths, judge, menu, opening, require,
)
from experiments.reef_engine import curriculum
from experiments.tidal_engine_dev import LOCK, OUT as SINGLE, PLAN, PRIOR
from experiments.tidal_engine_mix import MIX
from mqr.studies.tidal_engine import public
from mqr.studies.tidal_engine_online import Student, margins

LIVE = ROOT / 'analysis/tidal_engine_live_plan.md'
LIVE_LOCK = '8ad8f3d73525d6b71e8713c4f5d0a01e14a2752a3b5c0277c70a1cf65b2791de'
MIX_SHA = '36801595e6541a344c4435e8e3d9eb258c765fafcde82332cc2342376bbf2572'
OUT = DATA / 'tidal_engine_games.json'
SEEDS = tuple(range(30601, 30617))
N = 1536
EXTRA = 7 * 48


def inputs() -> dict:
    require(digest(PLAN) == LOCK and digest(LIVE) == LIVE_LOCK and digest(TEXTFILE) == LANGUAGE
            and digest(MIX) == MIX_SHA and json.loads(MIX.read_text())['previous'] == digest(SINGLE),
            'changed inputs')
    fields = [PLAN, LIVE, PRIOR, SINGLE, MIX, TEXTFILE, ROOT / 'experiments/tidal_engine.py',
              ROOT / 'mqr/studies/tidal_engine.py', ROOT / 'mqr/studies/tidal_engine_online.py',
              ROOT / 'experiments/reef_engine.py', ROOT / 'experiments/dune_engine.py',
              ROOT / 'experiments/tidal_engine_dev.py', ROOT / 'experiments/tidal_engine_mix.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in fields}


def nets() -> dict:
    return {name:[[np.array(w, np.float32) for w in ws] for ws in group]
            for name, group in json.loads(MIX.read_text())['weights'].items()}


def game(seed: int, index: int, carry: int | None, stream: list, keys: dict,
         model: Student, prior: list, engine, cache: dict | None) -> dict:
    b, delay = beginning(seed + 9000000, index, carry)
    events, visits = [], np.zeros(100, int)
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            j = index * 8 + k
            op, phrase = stream[j]
            code = keys[TEXT[op][phrase]]['code']
            pair = menu(b, random.Random(912000000 + 1000 * seed + j), 2)
            profile = public(b, delay, pair)
            x = margins(profile, pair, prior)
            move, buy, score = model.offer(x[code // 2], code, profile[2].fallback,
                                           review=index == 12)
            grade_at = b.copy()
            point = pair[move]
            b.play(point)
            delay.push(point)
            ticket = judge(engine, grade_at, pair, cache['events'][k] if cache else None)
            target = answer(op, pair, ticket)
            ok = 0 if target < 0 else (1 if move == target else -1)
            step = model.settle(ok if buy else None)
            events.append(dict(code=code, pair=pair, move=move, buy=buy, score=score,
                               verdict=ticket, ok=ok, step=step))
        else:
            point = auto_move(b, visits, None)
            b.play(point)
            if point != 100:
                visits[point] += 1
                delay.push(point)
        require(len(b.move_history) < 425, 'length')
    require(b.move_history[-2:] == [100, 100] and len(events) == 8, 'premature end')
    return dict(history=b.move_history, events=events, score=b.score()['margin_black'])


def session(seed: int, prior: list, keys: dict, engine, saved: dict | None) -> dict:
    source, stream = curriculum(seed)
    main = Student('shared', source)
    games, summary = {}, {}
    for kind, a, b in [('common', 0, 6), ('shared', 6, 13), ('split', 6, 13)]:
        if kind == 'common':
            model, carry = main, None
        else:
            model, carry = deepcopy(main), games['common'][-1]['history'][AT[0]]
            model.kind = kind
            model.switch()
            if kind == 'split':
                require(len(model.targets) == 0 and not model.examples and
                        np.array_equal(model.w, Student(kind, source).w), 'leak')
        games[kind] = []
        for i in range(a, b):
            previous = saved['games'][kind][i-a] if saved else None
            g = game(seed, i, carry, stream, keys, model, prior, engine, previous)
            games[kind].append(g)
            carry = g['history'][AT[0]]
        summary[kind] = dict(fees=model.buys, peak=model.peak, final=model.size(),
                             drift=model.drift, removed=model.removed, checks=model.checks,
                             targets=model.targets.tolist())
    return dict(source=source, stream=stream, summary=summary, games=games)


def matched(j: int, heuristic: bool) -> tuple:
    """Same first eight moves and menu random seed. Later paths evolve separately."""
    b, _, _ = opening(977000000 + j, 0)
    random_moves = random.Random(978000000 + j)
    visits = np.zeros(100, int)
    for t in range(8, AT[1 + j % 7]):
        if t in AT or not heuristic:
            point = menu(b, random_moves, 1)[0]
        else:
            point = auto_move(b, visits, None)
            require(point != 100, 'unexpected pass')
            visits[point] += 1
        b.play(point)
    return b, menu(b, random.Random(979000000 + j), 2)


def worker(args: tuple) -> tuple:
    rank, replay = args
    keys = json.loads(TEXTFILE.read_text())['keys']
    prior = nets()['point']
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (nullcontext() if replay else
           SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1))
    streams, tests = {}, {k:{} for k in ('panels', 'random', 'heuristic')}
    with ctx as e:
        for s in SEEDS[rank::2]:
            streams[str(s)] = session(s, prior, keys, e, cache['streams'][str(s)] if replay else None)
            print('stream', s, flush=True)
        for kind, bank in tests.items():
            for j in range(rank, N if kind == 'panels' else EXTRA, 2):
                if kind == 'panels':
                    b, _, r = opening(976000000 + j, j % 6)
                    pair = menu(b, r, 2)
                else:
                    b, pair = matched(j, kind == 'heuristic')
                ticket = judge(e, b, pair, cache[kind][str(j)] if replay else None)
                bank[str(j)] = dict(history=b.move_history, pair=pair, verdict=ticket)
            print(kind, rank, len(bank), flush=True)
    return streams, tests


def main(replay: bool = False) -> None:
    require(OUT.exists() == replay, 'existing real receipts require --replay')
    manifest = inputs()
    engine = [digest(f) for f in discover_sayuri_paths()]
    require(engine == json.loads(PRIOR.read_text())['engine'], 'teacher change')
    start = perf_counter()
    streams, tests = {}, {k:{} for k in ('panels', 'random', 'heuristic')}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block, part in pool.map(worker, [(rank, replay) for rank in (0, 1)]):
            streams.update(block)
            for kind in tests:
                tests[kind].update(part[kind])
    require(inputs() == manifest and len(streams) == len(SEEDS) and len(tests['panels']) == N,
            'collection')
    raw = dict(inputs=manifest, engine=engine, streams=streams, **tests)
    if replay:
        old = json.loads(OUT.read_text())
        old.pop('elapsed')
        require(raw == old, 'replay mismatch')
    else:
        raw.update(elapsed=perf_counter() - start)
        with OUT.open('x') as file:
            file.write(json.dumps(raw, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter() - start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
