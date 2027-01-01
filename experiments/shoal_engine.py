"""E25. Paid real moves, unobserved preferences, frozen bilingual cues and held-out exams."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter

import numpy as np

from experiments.lagoon_engine import (
    AT, DATA, ROOT, Delay, GoBoard, SayuriGTPClient, auto_move, bisectors, closest, digest,
    discover_sayuri_paths, field, menu, prior, target, task,
)
from mqr.studies.lagoon_loop import TABLE, TEXTS, load
from mqr.studies.shoal_engine import ARMS, SHADOW, Student, check, encode

PLAN = ROOT / 'analysis/shoal_engine_plan.md'
LOCK = 'c939ba3eb55d90f0073f192b858259daf7413d795ffe283b0002d8d00520aa36'
KEYS = '978ee3ae956995e1c48c3fd5553c38ac5827a3bd760f421419f700f68408043e'
OUT = DATA / 'shoal_engine_games.json'
SEEDS = tuple(range(25101, 25117))
N = 12
WARM = ('joint', 'simple', 'matched', 'char')


def course(seed: int) -> list:
    """Private generative environment. Preferences and topic indices never enter Student."""
    r = random.Random(310000000+seed)
    base = [r.randrange(2) for _ in range(8)]
    roles = [dict(user=-1, mode=1, bits=base, order=r.sample(range(8), 8), batch=0)]
    special = r.randrange(3)
    for user, batch in enumerate(r.sample((1, 2, 3), 3)):
        mode = 0 if user == special else r.choice((-1, 1))
        bits = [x^int(mode < 0) for x in base] if mode else [r.randrange(2) for _ in range(8)]
        roles.append(dict(user=user, mode=mode, bits=bits, order=r.sample(range(8), 8), batch=batch))
    return roles


def message(topic: int, batch: int) -> tuple:
    """A bilingual request. Only the two verbatim strings will be presented."""
    return TEXTS[topic][2*batch:2*batch+2]


def present(students: list, text: tuple, keys: dict) -> None:
    for s in students:
        s.start_request(text, encode(text, None if s.name == 'char' else keys))


def commit(students: list, vote: float, old: tuple | None = None) -> list:
    if old:
        return [s.revisit(*old, vote) for s in students]
    proposals = []
    for s in students:
        proposals.append(s.offer(vote, proposals[0][1] if s.name in SHADOW else None))
    check(all(a[1] == proposals[0][1] for a in proposals), 'billing mismatch')
    return proposals


def label(students: list, proposals: list, ref: int, pair: list, bit: int, old: bool) -> list:
    correct = closest([ref], pair, 0)^bit
    scores = [int(choice == correct) for choice, _ in proposals]
    if not old:
        for s, ok, (_, paid) in zip(students, scores, proposals):
            s.settle(bool(ok) if paid else None)
    return scores


def calibrate(seed: int, role: dict, model: tuple, keys: dict, judge, cache: list | None) -> tuple:
    students = [Student(name) for name in WARM]
    for s in students:
        s.enter(-1)
    events = []
    for i, topic in enumerate(role['order']):
        present(students, message(topic, 0), keys)
        for j in range(2):
            key = 320000000+seed*100+2*i+j
            b, pairs, votes, _ = task(key, N, model)
            k = int(np.argmax(abs(votes-.5)))
            vote = float(votes[k])
            proposals = commit(students, vote)
            check(len(set(proposals)) == 1 and proposals[0][1], 'non-equivalent calibration')
            original = b.copy()
            b.play(pairs[k][proposals[0][0]])
            ref = target(judge, original) if cache is None else cache[len(events)]['ref']
            check(ref < 100 and original.is_legal(ref), 'teacher calibration point')
            scores = label(students, proposals, ref, pairs[k], role['bits'][topic], False)
            events.append(dict(course=i, vote=vote, pair=pairs[k], ref=ref, ok=scores[0],
                               choice=proposals[0][0], history=original.move_history))
            if abs(students[0].value) >= .7:
                break
        for s in students:
            s.end_request()
    for s in students:
        s.leave()
    return {s.name:s for s in students}, events


def beginning(seed: int, index: int, carry: int | None) -> tuple:
    b, d = GoBoard(10), Delay(8)
    r = random.Random(330000000+seed*100+index)
    for j in range(8):
        point = carry if not j and carry is not None else menu(b, r, 1)[0]
        b.play(point)
        d.push(point)
    return b, d


def scenario(roles: list, idx: int) -> tuple:
    old = idx >= 18
    user, j = (idx-18, 0) if old else divmod(idx, 6)
    role = roles[1+user]
    topic = role['order'][j]
    return old, user, j, message(topic, role['batch']), role['bits'][topic]


def play(seed: int, index: int, carry: int | None, roles: list, students: list, model: tuple,
         keys: dict, judge, cache: dict | None) -> dict:
    b, d = beginning(seed, index, carry)
    visits, events = np.zeros(100, int), []
    before = [{(i, t):reg.read(t) for i, reg in s.bank.items() for t in reg.tags}
              for s in students]
    while not b.game_over:
        t = len(b.move_history)
        policy = field(b, d, model) if b.to_play == 1 else None
        if t in AT:
            pos = AT.index(t)
            idx = 2*index+pos//2
            old, user, j, text, bit = scenario(roles, idx)
            if not old and pos % 2 == 0:
                if j == 0:
                    for s in students:
                        s.enter(user)
                present(students, text, keys)
            r = random.Random(340000000+seed*100+4*index+pos)
            pairs = [menu(b, r, 2) for _ in range(N)]
            votes = (bisectors(np.asarray(pairs)) @ policy[2]).clip(0., 1.)
            k = int(np.argmax(abs(votes-.5)))
            vote = float(votes[k])
            scores0 = [s.bank[user].read(text) if old else s.value for s in students]
            proposals = commit(students, vote, (user, text) if old else None)
            point = pairs[k][proposals[0][0]]
            original = b.copy()
            b.play(point)
            d.push(point)
            # No target coordinate or correctness is available until after the physical move.
            ref = target(judge, original) if cache is None else cache['events'][pos]['ref']
            check(ref < 100 and original.is_legal(ref), 'teacher live point')
            scores = label(students, proposals, ref, pairs[k], bit, old)
            scores1 = scores0 if old else [s.value for s in students]
            event = dict(vote=vote, pair=pairs[k], selected=k, ref=ref, proposals=proposals,
                         correct=scores, before=scores0, after=scores1)
            if not old and pos % 2:
                for s in students:
                    s.end_request()
                if j == 5:
                    event['polarity'] = [s.polarity(s.receipts) for s in students]
                    for s in students:
                        s.leave()
                    event['library'] = [len(s.library) for s in students]
            events.append(event)
        else:
            a = auto_move(b, visits, None if policy is None else policy[2])
            b.play(a)
            if a != 100:
                visits[a] += 1
                d.push(a)
        check(len(b.move_history) < 425, 'non-terminal')
    drift = max([abs(s.bank[u].read(t)-v) for s, old in zip(students, before)
                 for (u, t), v in old.items()]+[0.])
    check(len(events) == 4 and b.move_history[-2:] == [100, 100] and drift < 1.e-12,
          'incomplete game or violated past behavior')
    return dict(history=b.move_history, events=events, score=b.score()['margin_black'], drift=drift)


def session(seed: int, model: tuple, keys: dict, judge, replay: dict | None) -> dict:
    roles = course(seed)
    pool, warm = calibrate(seed, roles[0], model, keys, judge, replay['warm'] if replay else None)
    games = {}
    for name in ARMS:
        students = [pool[name] if name in pool else Student(name)]
        if name == 'joint':
            students.extend(pool[n] for n in SHADOW)
        carry, data = None, []
        for idx in range(10):
            cache = replay['games'][name][idx] if replay else None
            data.append(play(seed, idx, carry, roles, students, model, keys, judge, cache))
            carry = data[-1]['history'][8]
        games[name] = data
    return dict(roles=roles, warm=warm, games=games)


def worker(args: tuple) -> tuple:
    rank, model, replay = args
    keys = load()
    stored = json.loads(OUT.read_text()) if replay else None
    ctx = nullcontext() if replay else SayuriGTPClient(
        *discover_sayuri_paths(), board_size=10, threads=1, playouts=1)
    data, exams = {}, {}
    with ctx as e:
        for seed in SEEDS[rank::2]:
            cache = stored['streams'][str(seed)] if replay else None
            data[str(seed)] = session(seed, model, keys, e, cache)
            print('completed', seed, flush=True)
        for j in range(rank, 192, 2):
            b, pairs, votes, _ = task(350000000+j, N, model)
            k = int(np.argmax(abs(votes-.5)))
            ref = stored['exams'][str(j)]['ref'] if replay else target(e, b)
            check(ref < 100 and b.is_legal(ref), 'teacher exam point')
            result = []
            for idx in (k, 0):
                expected = closest([ref], pairs[idx], 0)
                result.append(float(np.sign(votes[idx]-.5)*(expected-.5)))
            exams[str(j)] = dict(history=b.move_history, ref=ref, gains=result, index=k)
    return data, exams


def main(replay: bool = False) -> None:
    check(digest(PLAN) == LOCK and digest(TABLE) == KEYS, 'design or language keys changed')
    check(replay or not OUT.exists(), 'use --replay for existing data')
    start = perf_counter()
    model, key = prior()
    live_start = perf_counter()
    streams, exams = {}, {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block, part in pool.map(worker, [(i, model, replay) for i in (0, 1)]):
            streams.update(block)
            exams.update(part)
    record = dict(plan=LOCK, proxy=key, keys=KEYS, streams=streams, exams=exams,
                  engine=[digest(p) for p in discover_sayuri_paths()])
    if replay:
        orig = json.loads(OUT.read_text())
        orig.pop('seconds')
        orig.pop('proxy_seconds')
        check(json.loads(json.dumps(record)) == orig, 'replay mismatch')
    else:
        record['seconds'] = perf_counter()-live_start
        record['proxy_seconds'] = live_start-start
        OUT.write_text(json.dumps(record, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                       +'\n')
    print('verified', perf_counter()-start, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
