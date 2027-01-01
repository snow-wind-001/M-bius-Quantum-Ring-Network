"""E26. Live no-prepayment sessions. Purchase real engine verdicts selectively."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter

import numpy as np

from experiments.shoal_engine import (
    AT, DATA, N, ROOT, SayuriGTPClient, auto_move, beginning, bisectors, closest, digest,
    discover_sayuri_paths, encode, field, menu, message, prior, target, task,
)
from mqr.studies.shoal_loop_views import PRIOR, VIEWS, load
from mqr.studies.sounder_engine import ARMS, SHADOW, Student, check

PLAN = ROOT/'analysis/sounder_engine_plan.md'
LOCK = '7331a09842f4e8ea675129312595a04352b4bad047d31b7bf95f977299225913'
OLD = 'da5a3721263b515d61f0e36b591c321a780b31255b1ce8f9724663e8788a0737'
FRESH = 'b33e87621d64e1b647a0d0686dc1169d4c433395c9394a561b46ade4d28506ee'
OUT = DATA/'sounder_engine_games.json'
SEEDS = tuple(range(26101, 26125))


def curriculum(seed: int) -> tuple:
    """Private signs and topic IDs are accessible only inside simulation and grading."""
    r = random.Random(410000000+seed)
    base = [r.randrange(2) for _ in range(8)]
    roles = []
    kinds = ['shared']*3+['weak', 'independent']
    r.shuffle(kinds)
    for kind, batch in zip(kinds, r.sample(range(5), 5)):
        flip = r.randrange(2)
        exceptions = r.sample(range(8), 2) if kind == 'weak' else []
        bits = [x^flip^int(j in exceptions) for j, x in enumerate(base)]
        if kind == 'independent':
            bits = [r.randrange(2) for _ in range(8)]
        roles.append(dict(kind=kind, batch=batch, bits=bits, order=r.sample(range(8), 8)))
    stream = [[u, k] for u in range(5) for k in range(6)]
    stream.extend([u, k] for u in r.sample(range(5), 5) for k in (6, 0))
    return roles, stream


def request(roles: list, stream: list, idx: int) -> tuple:
    user, position = stream[idx]
    role = roles[user]
    topic = role['order'][position]
    return user, message(topic, role['batch']), role['bits'][topic]


def game(seed: int, idx: int, carry: int | None, roles: list, stream: list, group: list,
         keys: dict, model: tuple, engine, replay: dict | None) -> dict:
    b, d = beginning(seed+1000000, idx, carry)
    visits, events = np.zeros(100, int), []
    old = [{(u, t):state.archive.read(t) for u, state in s.users.items()
            for t in state.archive.tags} for s in group]
    while not b.game_over:
        t = len(b.move_history)
        policy = field(b, d, model) if b.to_play == 1 else None
        if t in AT:
            pos = AT.index(t)
            j = 4*idx+pos
            user, text, bit = request(roles, stream, j)
            r = random.Random(440000000+seed*100+j)
            pairs = [menu(b, r, 2) for _ in range(N)]
            votes = (bisectors(np.asarray(pairs))@policy[2]).clip(0., 1.)
            k = int(np.argmax(abs(votes-.5)))
            vote = float(votes[k])
            proposals = []
            for s in group:
                key = encode(text, None if s.name == 'char' else keys)
                forced = proposals[0][1] if s.name in SHADOW else None
                proposals.append(s.offer(user, text, key, vote, forced))
            buy = proposals[0][1]
            check(all(p[1] == buy for p in proposals), 'different shadow payment')
            original = b.copy()
            chosen = pairs[k][proposals[0][0]]
            b.play(chosen)
            d.push(chosen)
            # Only now is the already played position submitted for an independent GTP score.
            ref = target(engine, original) if replay is None else replay['events'][pos]['ref']
            check(ref < 100 and original.is_legal(ref), 'reference')
            answer = closest([ref], pairs[k], 0)^bit
            hits = [int(row[0] == answer) for row in proposals]
            for s, ok in zip(group, hits):
                s.settle(bool(ok) if buy else None)
            events.append(dict(vote=vote, pair=pairs[k], index=k, ref=ref, proposals=proposals,
                               correct=hits))
        else:
            a = auto_move(b, visits, None if policy is None else policy[2])
            b.play(a)
            if a != 100:
                visits[a] += 1
                d.push(a)
        check(len(b.move_history)<425, 'end condition')
    shift = max([abs(s.users[u].archive.read(t)-v) for s, saved in zip(group, old)
                 for (u, t), v in saved.items()]+[0.])
    check(len(events)==4 and b.move_history[-2:]==[100, 100] and shift<1.e-12,
          'incomplete or changed snapshot')
    return dict(history=b.move_history, events=events, drift=shift, score=b.score()['margin_black'])


def session(seed: int, keys: dict, model: tuple, engine, archive: dict | None) -> dict:
    roles, stream = curriculum(seed)
    games, fees = {}, {}
    for arm in ARMS:
        group = [Student(arm)]
        if arm == 'guard':
            group.extend(Student(a) for a in SHADOW)
        carry = None
        games[arm] = []
        for i in range(10):
            saved = archive['games'][arm][i] if archive else None
            record = game(seed, i, carry, roles, stream, group, keys, model, engine, saved)
            carry = record['history'][8]
            games[arm].append(record)
        for s in group:
            fees[s.name] = s.fee
    return dict(roles=roles, stream=stream, games=games, fees=fees)


def worker(args: tuple) -> tuple:
    rank, model, replay = args
    keys = load()
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = nullcontext() if replay else SayuriGTPClient(
        *discover_sayuri_paths(), board_size=10, threads=1, playouts=1)
    rows, panels = {}, {}
    with ctx as e:
        for seed in SEEDS[rank::2]:
            prev = cache['streams'][str(seed)] if replay else None
            rows[str(seed)] = session(seed, keys, model, e, prev)
            print('complete', seed, flush=True)
        for j in range(rank, 192, 2):
            b, pairs, votes, _ = task(450000000+j, N, model)
            k = int(np.argmax(abs(votes-.5)))
            ref = cache['panels'][str(j)]['ref'] if replay else target(e, b)
            check(ref < 100 and b.is_legal(ref), 'exam reference')
            panels[str(j)] = dict(history=b.move_history, ref=ref, index=k, pairs=[pairs[k], pairs[0]],
                                  votes=[float(votes[k]), float(votes[0])])
    return rows, panels


def main(replay: bool = False) -> None:
    check(digest(PLAN)==LOCK and digest(PRIOR)==OLD and digest(VIEWS)==FRESH, 'design changed')
    check(replay or not OUT.exists(), 'use --replay')
    start = perf_counter()
    model, key = prior()
    live_start = perf_counter()
    streams, panels = {}, {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block, part in pool.map(worker, [(i, model, replay) for i in (0, 1)]):
            streams.update(block)
            panels.update(part)
    data = dict(plan=LOCK, proxy=key, old=OLD, fresh=FRESH, streams=streams, panels=panels,
                engine=[digest(p) for p in discover_sayuri_paths()])
    if replay:
        orig = json.loads(OUT.read_text())
        orig.pop('seconds')
        orig.pop('proxy_seconds')
        check(json.loads(json.dumps(data)) == orig, 'replay mismatch')
    else:
        data.update(seconds=perf_counter()-live_start, proxy_seconds=live_start-start)
        OUT.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')
    print('verified', perf_counter()-start)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
