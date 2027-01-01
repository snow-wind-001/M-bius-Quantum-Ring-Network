"""E24. Unknown reliability. All recommendations precede a real GTP response."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter

import numpy as np

from experiments.fjord_engine_continue import AT, Delay, GoBoard, auto_move, field
from experiments.inlet_engine import (
    DATA, LOG as DEVELOPMENT, ROOT, SayuriGTPClient, bisectors, closest, digest,
    discover_sayuri_paths, environment, menu, prior, target, task,
)
from mqr.studies.lagoon_engine import ARMS, Learner, require

PLAN = ROOT / 'analysis/lagoon_engine_plan.md'
LOCK = '886ff5f9045da5885e7856b5f4a37284bb4ee190c52fa4812056d5c9532bffcc'
OLD = '9a3214f379e0a988cdbc66513f4deeee2ec3482890bb9e32e9d3bc40d37a4699'
SEEDS = tuple(range(24101, 24117))
OUT = DATA / 'lagoon_engine_games.json'


def schedule(seed: int) -> tuple:
    """Simulation only. A random pair of sources exchanges roles without notice."""
    r = random.Random(255000000+seed)
    modes = [1, 0, -1]
    r.shuffle(modes)
    swap = r.sample(range(3), 2)
    change = r.randint(9, 15)
    signals = []
    for i in range(24):
        if i == change:
            u, v = swap
            modes[u], modes[v] = modes[v], modes[u]
        if i % 3 == 0:
            rooms = r.sample(range(3), 3)
        a = rooms[i % 3]
        rule = modes[a]
        sign = rule*(-1 if r.randrange(16) == 0 else 1) if rule else r.choice([-1, 1])
        signals.append((a, rule, sign))
    return change, swap, signals


def tune() -> dict:
    """Development uses only old structured all-buy first receipts and their orientation."""
    require(digest(DEVELOPMENT) == OLD and digest(PLAN) == LOCK, 'wrong design')
    dev = json.loads(DEVELOPMENT.read_text())['students']
    streams = []
    for seed in range(23101, 23133):
        rows = dev[str(seed)]['arms']['structured']['full']
        pool = [(2*x['p'][1]-1)*(1-2*c.orientations[0])
                for c, x in zip(environment(seed)[:17], rows)]
        require(len(pool) == 17, 'development data')
        r = random.Random(700000+seed)
        streams.append([(a, y, y*r.choice(pool)) for a, _, y in schedule(700000+seed)[2]])
    scores, counts = [], []
    for hazard in (.04, .12, .25):
        for strength in (.75, .94):
            loss = []
            v = np.array([strength, 0., -strength])
            for seq in streams:
                q = np.full((3, 3), 1/3)
                for a, y, z in seq:
                    q[a] = (1-hazard)*q[a] + hazard/3
                    loss.append((y-q[a]@v)**2/4)
                    q[a] *= 1 + v*z
                    q[a] /= q[a].sum()
            scores.append((float(np.mean(loss)), hazard, strength))
    for decay in (.3, .6, .9):
        loss = []
        for seq in streams:
            count = np.zeros((3, 2))
            for a, y, z in seq:
                loss.append((y-count[a, 0]/(.5+count[a, 1]))**2/4)
                count[a] = decay*count[a]+[z, 1.]
        counts.append((float(np.mean(loss)), decay))
    return dict(parameters=(*min(scores)[1:], min(counts)[1]), switch=scores, recent=counts)


def courses(seed: int) -> tuple:
    """Teacher-only sign and source annotations, never passed to the student."""
    tree = environment(seed)[:7]
    used = {4*c.speaker+c.phrase for c in tree}
    speaker = {c.speaker:c.orientations[0]^c.reverse for c in tree}
    word = {c.phrase:c.reverse for c in tree}
    edges = sorted(set(range(16))-used)
    r = random.Random(259000000+seed)
    pool = [r.sample(edges, 8) for _ in range(3)]
    change, swap, seq = schedule(seed)
    cmds = []
    for room, mode, sign in seq:
        k = pool[room].pop()
        bit = speaker[k//4]^word[k%4]^int(sign < 0)
        cmds.append(dict(room=room, edge=k, bit=bit, mode=mode, sign=sign))
    return change, swap, cmds + [cmds[0], cmds[2]]


def calibrate(seed: int, model: tuple, judge, params: tuple, cache: list | None) -> tuple:
    s = Learner('tree', params)
    rows = []
    for phase, c in enumerate(environment(seed)[:7]):
        bit = c.orientations[0]
        s.begin_task(c.speaker*4+c.phrase, 3)
        for j in range(5):
            b, pairs, votes, slot = task(260000000+seed*100+phase*5+j, 9, model)
            action, paid, k, response = s.offer(votes, slot)
            require(paid, 'calibration')
            original = b.copy()
            b.play(pairs[0][action])
            ref = target(judge, original) if cache is None else cache[len(rows)]['ref']
            require(ref < 100 and original.is_legal(ref), 'calibration ref')
            verdict = bool(response == (closest([ref], pairs[k], 0)^slot^bit))
            s.settle(verdict)
            rows.append(dict(action=action, verdict=verdict, probe=k, ref=ref, phase=phase, p=s.p))
            if s.stopped:
                break
        s.finish()
    return s, rows


def game(seed: int, index: int, carry: int | None, cmds: list, group: list,
         model: tuple, judge, replay: dict | None) -> dict:
    b, d = GoBoard(10), Delay(8)
    r = random.Random(270000000+seed*100+index)
    for j in range(8):
        a = carry if not j and carry is not None else menu(b, r, 1)[0]
        b.play(a)
        d.push(a)
    visits = np.zeros(100, int)
    events = []
    while not b.game_over:
        turn = len(b.move_history)
        plan = field(b, d, model) if b.to_play == 1 else None
        if turn in AT:
            pos = AT.index(turn)
            c = cmds[2*index+pos//2]
            if pos % 2 == 0:
                old = [{k:s.archive.read(k) for k in np.flatnonzero(s.archive.seen)}
                       for s in group]
                for s in group:
                    s.begin_task(c['edge'], c['room'])
                    require(s.revisit == (index == 12), 'wrong novelty')
            r = random.Random(280000000+seed*100+4*index+pos)
            pairs, slot = [menu(b, r, 2) for _ in range(9)], r.randrange(2)
            votes = (bisectors(np.asarray(pairs)) @ plan[2]).clip(0., 1.)
            before = [s.p for s in group]
            commits = [group[0].offer(votes, slot)]
            action, paid, probe, _ = commits[0]
            if len(group) == 2:
                commits.append(group[1].offer(votes, slot, paid))
                require(commits[1][1:3] == commits[0][1:3], 'unmatched signal')
            original = b.copy()
            chosen = pairs[0][action]
            b.play(chosen)
            d.push(chosen)
            ref = target(judge, original) if replay is None else replay['events'][pos]['ref']
            require(ref < 100 and original.is_legal(ref), 'invalid teacher point')
            side = slot ^ c['bit']
            answer = closest([ref], pairs[0], 0) ^ side
            probe_answer = closest([ref], pairs[probe], 0) ^ side
            for s, decision in zip(group, commits):
                s.settle(bool(decision[3] == probe_answer) if paid else None)
            e = dict(pair=pairs[0], clarify=pairs[probe], slot=slot, commits=commits, ref=ref,
                     paid=paid, correct=[int(v[0] == answer) for v in commits], before=before,
                     trust=[s.trust for s in group], after=[s.p for s in group])
            if pos % 2:
                e['step'] = [s.finish() for s in group]
                e['drift'] = max([abs(s.archive.read(k)-p) for s, saved in zip(group, old)
                                  for k, p in saved.items()] + [0.])
                require(e['drift'] < 1.e-12, 'register')
            events.append(e)
        else:
            a = auto_move(b, visits, None if plan is None else plan[2])
            b.play(a)
            if a != 100:
                visits[a] += 1
                d.push(a)
        require(len(b.move_history) < 425, 'visit accounting')
    require(len(events) == 4 and b.move_history[-2:] == [100, 100], 'incomplete trajectory')
    return dict(events=events, history=b.move_history, score=b.score()['margin_black'])


def run(seed: int, model: tuple, judge, params: tuple, cached: dict | None) -> dict:
    initial, rows = calibrate(seed, model, judge, params, None if not cached else cached['warm'])
    change, swap, cmds = courses(seed)
    arms = {}
    for arm in ARMS:
        group = [Learner(arm, params)]
        if arm == 'switch':
            group.append(Learner('tree', params, True))
        if arm not in ('local', 'late'):
            for s in group:
                s.archive = deepcopy(initial.archive)
                size = s.q.shape[1]
                s.q = np.repeat(initial.q/size, size, 1)
        history, carry = [], None
        for idx in range(13):
            cache = cached['arms'][arm][idx] if cached else None
            history.append(game(seed, idx, carry, cmds, group, model, judge, cache))
            carry = history[-1]['history'][8]
        arms[arm] = history
    return dict(change=change, swap=swap, commands=cmds, warm=rows, arms=arms)


def worker(args: tuple) -> dict:
    rank, model, params, replay = args
    archived = json.loads(OUT.read_text())['streams'] if replay else {}
    ctx = nullcontext() if replay else SayuriGTPClient(
        *discover_sayuri_paths(), board_size=10, threads=1, playouts=1)
    result = {}
    with ctx as e:
        for seed in SEEDS[rank::2]:
            result[str(seed)] = run(seed, model, e, params, archived.get(str(seed)))
            print('completed', seed, flush=True)
    return result


def main(replay: bool = False) -> None:
    require(replay or not OUT.exists(), 'existing records, use --replay')
    start = perf_counter()
    dev = tune()
    print('frozen parameters', dev, flush=True)
    model, key = prior()
    streams = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for part in pool.map(worker, [(rank, model, dev['parameters'], replay) for rank in (0, 1)]):
            streams.update(part)
    record = dict(plan=LOCK, previous=OLD, proxy=key, development=dev, streams=streams,
                  engine=[digest(p) for p in discover_sayuri_paths()])
    serialized = json.dumps(record, separators=(',', ':'), allow_nan=False)
    if replay:
        saved = json.loads(OUT.read_text())
        saved.pop('seconds')
        require(json.loads(serialized) == saved, 'replay mismatch')
    else:
        record['seconds'] = perf_counter()-start
        OUT.write_text(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
    print('verified', perf_counter()-start, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
