"""E29. Two-source prospective Sayuri test with an independently driven reset arm."""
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
from experiments.reef_engine_dev import DEV, FILES, LOCK, PLAN, training
from mqr.studies.reef_engine import view
from mqr.studies.reef_engine_online import Online, seed_state

LIVE = ROOT / 'analysis/reef_engine_live_plan.md'
LIVE_LOCK = '34f707c8cf3512372bcb8dc07d8f75c84e80a4720e1d1b8ea326f7b01e146ae8'
DEV_LOCK = 'bd04f156078432f45931297bcd6bc4247c66e367f115af55cfcd8fbf4c774560'
OUT = DATA / 'reef_engine_games.json'
SEEDS = tuple(range(29601, 29617))
N = 768


def locked() -> dict:
    require(digest(LIVE) == LIVE_LOCK and digest(PLAN) == LOCK and digest(DEV) == DEV_LOCK
            and digest(TEXTFILE) == LANGUAGE, 'wrong plan or language keys')
    files = [LIVE, PLAN, DEV, TEXTFILE, *FILES, ROOT / 'mqr/studies/reef_engine.py',
             ROOT / 'mqr/studies/reef_engine_online.py', ROOT / 'experiments/reef_engine_dev.py',
             ROOT / 'experiments/reef_engine.py', ROOT / 'experiments/dune_engine.py']
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def curriculum(seed: int) -> tuple:
    r = random.Random(880000000 + seed)
    source = (seed + 1) % 2
    old = 2 * source + r.randrange(2)
    new = 2 * (1 - source) + r.randrange(2)
    sequence = [[op, k] for op in (old, old ^ 1, new, new ^ 1)
                for k in r.sample([0, 1] * 12, 24)]
    return source, sequence + [[op, r.randrange(2)] for op in r.sample([old, old ^ 1] * 4, 8)]


def game(seed: int, i: int, carry: int | None, stream: list, keys: dict,
         model: Online, engine, cache: dict | None) -> dict:
    b, delay = beginning(seed + 8000000, i, carry)
    events, visits = [], np.zeros(100, int)
    while not b.game_over:
        t = len(b.move_history)
        if t in AT:
            k = AT.index(t)
            j = i * 8 + k
            op, phrase = stream[j]
            code = keys[TEXT[op][phrase]]['code']
            pair = menu(b, random.Random(891000000 + 1000 * seed + j), 2)
            obs = view(b, delay, pair)
            move, buy, score = model.offer(obs, code, review=i == 12)
            grade_at = b.copy()
            point = pair[move]
            b.play(point)
            delay.push(point)
            # Engine is called strictly after the student's choice has changed the board.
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


def session(seed: int, states: list, keys: dict, engine, saved: dict | None) -> dict:
    source, stream = curriculum(seed)
    main = Online('shared', states[source], source)
    games, summary = {}, {}
    for kind, a, b in [('common', 0, 6), ('shared', 6, 13), ('split', 6, 13)]:
        if kind == 'common':
            model, carry = main, None
        else:
            model, carry = deepcopy(main), games['common'][-1]['history'][AT[0]]
            model.kind = kind
        games[kind] = []
        for i in range(a, b):
            previous = saved['games'][kind][i-a] if saved else None
            g = game(seed, i, carry, stream, keys, model, engine, previous)
            games[kind].append(g)
            carry = g['history'][AT[0]]
        summary[kind] = dict(fees=model.buys, peak=model.peak, final=model.size(),
                             drift=model.drift, rejects=model.rejected, checks=model.checks,
                             retract=model.retractions, targets=model.targets.tolist())
    return dict(source=source, stream=stream, summary=summary, games=games)


def worker(args: tuple) -> tuple:
    rank, states, replay = args
    keys = json.loads(TEXTFILE.read_text())['keys']
    cache = json.loads(OUT.read_text()) if replay else {}
    manager = (nullcontext() if replay else
               SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1))
    streams, panels = {}, {}
    with manager as e:
        for s in SEEDS[rank::2]:
            streams[str(s)] = session(s, states, keys, e, cache['streams'][str(s)] if replay else None)
            print('stream', s, flush=True)
        for j in range(rank, N, 2):
            b, _, r = opening(930000000 + j, j % 6)
            pair = menu(b, r, 2)
            ticket = judge(e, b, pair, cache['panels'][str(j)] if replay else None)
            panels[str(j)] = dict(history=b.move_history, pair=pair, verdict=ticket)
    return streams, panels


def main(replay: bool = False) -> None:
    require(OUT.exists() == replay, 'existing real receipts require --replay')
    inputs = locked()
    start = perf_counter()
    sets, fees = training()
    states = [seed_state(records, i) for i, records in enumerate(sets)]
    initial = perf_counter() - start
    print('seeded', fees, 'elapsed', initial, flush=True)
    rows, panels = {}, {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block, tests in pool.map(worker, [(rank, states, replay) for rank in (0, 1)]):
            rows.update(block)
            panels.update(tests)
    require(locked() == inputs and len(rows) == 16 and len(panels) == N, 'collection')
    engine = [digest(f) for f in discover_sayuri_paths()]
    require(engine == json.loads(next(iter(FILES)).read_text())['engine'], 'teacher change')
    raw = dict(inputs=inputs, fees=fees, engine=engine, streams=rows, panels=panels)
    if replay:
        old = json.loads(OUT.read_text())
        old.pop('elapsed')
        old.pop('initial')
        require(raw == old, 'replay mismatch')
    else:
        raw.update(elapsed=perf_counter() - start, initial=initial)
        with OUT.open('x') as file:
            file.write(json.dumps(raw, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter() - start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)

