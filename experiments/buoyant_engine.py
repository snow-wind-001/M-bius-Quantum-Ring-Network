"""E27. Public objectives, live independent GTP grading after move and purchase."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter

import numpy as np

from experiments.buoyant_engine_text import OUT as TEXTFILE, TEXT
from experiments.fjord_engine import opening
from experiments.shoal_engine import (
    AT,
    DATA,
    ROOT,
    SayuriGTPClient,
    auto_move,
    beginning,
    closest,
    digest,
    discover_sayuri_paths,
    menu,
)
from mqr.studies.buoyant_engine import ARMS, SHADOW, Student, features, require

PLAN = ROOT / 'analysis/buoyant_engine_plan.md'
LOCK = 'f3a2342619a60b104b58c9341be6c805c0acbd2e8631dcb065eac9c1c677cd7c'
LANGUAGE = 'c4dfcb4fc9ebd0a83839f0081e2035ba721edec990b776123544986425c16c1e'
OUT = DATA / 'buoyant_engine_games.json'
SEEDS = tuple(range(27101, 27117))


def curriculum(seed: int) -> list:
    r = random.Random(510000000 + seed)
    first = [r.randrange(2), 2 + r.randrange(2)]
    r.shuffle(first)
    late = [q ^ 1 for q in first]
    r.shuffle(late)
    stream = [[op, j] for op in first + late for j in r.sample([0, 1] * 6, 12)]
    return stream + [[op, r.randrange(2)] for op in r.sample(range(4), 4)]


def judge(e, b, pair: list, cached: dict | None) -> dict:
    if cached:
        return cached['verdict']
    p = e.raw_policy(b)
    ref = max(b.legal_moves(include_pass=False), key=lambda a: (p[a], -a))
    return dict(ref=ref, probabilities=[float(p[a]) for a in pair])


def answer(op: int, pair: list, verdict: dict) -> int:
    a, b = verdict['probabilities']
    high = int((b, -pair[1]) > (a, -pair[0]))
    near = closest([verdict['ref']], pair, 0)
    return (high, 1 - high, near, 1 - near)[op]


def game(
    seed: int,
    idx: int,
    carry: int | None,
    stream: list,
    group: list,
    keys: dict,
    engine,
    replay: dict | None,
) -> dict:
    b, d = beginning(seed + 2000000, idx, carry)
    visits, events = np.zeros(100, int), []
    while not b.game_over:
        turn = len(b.move_history)
        if turn in AT:
            pos = AT.index(turn)
            j = 4 * idx + pos
            op, k = stream[j]
            code = keys[TEXT[op][k]]['code']
            pair = menu(b, random.Random(540000000 + seed * 100 + j), 2)
            x = features(b, d, pair)
            proposals = []
            for s in group:
                same = proposals[0][1] if s.mode in ('matched', 'unprotected') else None
                proposals.append(s.offer(code, x, review=idx == 12, same=same))
            original = b.copy()
            point = pair[proposals[0][0]]
            b.play(point)
            d.push(point)
            verdict = judge(engine, original, pair, replay['events'][pos] if replay else None)
            truth = answer(op, pair, verdict)
            hits = [int(row[0] == truth) for row in proposals]
            steps = [
                s.settle(bool(ok) if row[1] else None) for s, ok, row in zip(group, hits, proposals)
            ]
            events.append(
                dict(
                    code=code,
                    pair=pair,
                    x=x.tolist(),
                    verdict=verdict,
                    proposals=proposals,
                    correct=hits,
                    steps=steps,
                )
            )
        else:
            a = auto_move(b, visits, None)
            b.play(a)
            if a != 100:
                visits[a] += 1
                d.push(a)
        require(len(b.move_history) < 425, 'end')
    require(len(events) == 4 and b.move_history[-2:] == [100, 100], 'terminal')
    return dict(history=b.move_history, events=events, score=b.score()['margin_black'])


def session(seed: int, keys: dict, engine, archive: dict | None) -> dict:
    stream = curriculum(seed)
    games, fees = {}, {}
    for arm in ARMS:
        group = [Student(arm)]
        if arm == 'active':
            group.extend(Student(a) for a in SHADOW)
        carry = None
        games[arm] = []
        for i in range(13):
            saved = archive['games'][arm][i] if archive else None
            record = game(seed, i, carry, stream, group, keys, engine, saved)
            carry = record['history'][8]
            games[arm].append(record)
        for s in group:
            fees[s.mode] = s.fee
    return dict(stream=stream, games=games, fees=fees)


def worker(args: tuple) -> tuple:
    rank, replay = args
    keys = json.loads(TEXTFILE.read_text())['scores']
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (
        nullcontext()
        if replay
        else SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1)
    )
    rows, panels = {}, {}
    with ctx as e:
        for seed in SEEDS[rank::2]:
            prev = cache['streams'][str(seed)] if replay else None
            rows[str(seed)] = session(seed, keys, e, prev)
            print('complete', seed, flush=True)
        for j in range(rank, 192, 2):
            b, d, r = opening(550000000 + j, j % 6)
            pair = menu(b, r, 2)
            x = features(b, d, pair)
            record = judge(e, b, pair, cache['panels'][str(j)] if replay else None)
            panels[str(j)] = dict(history=b.move_history, pair=pair, x=x.tolist(), verdict=record)
    return rows, panels


def main(replay: bool = False) -> None:
    require(digest(PLAN) == LOCK and digest(TEXTFILE) == LANGUAGE, 'plan changed')
    require(replay or not OUT.exists(), 'use --replay')
    start = perf_counter()
    streams, panels = {}, {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block, part in pool.map(worker, [(i, replay) for i in (0, 1)]):
            streams.update(block)
            panels.update(part)
    data = dict(
        plan=LOCK,
        language=LANGUAGE,
        streams=streams,
        panels=panels,
        engine=[digest(p) for p in discover_sayuri_paths()],
    )
    if replay:
        orig = json.loads(OUT.read_text())
        orig.pop('seconds')
        require(json.loads(json.dumps(data)) == orig, 'replay')
    else:
        data.update(seconds=perf_counter() - start)
        OUT.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter() - start)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
