"""E22. Causal review on 10x10 games with real continuations and rule-based endings."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from experiments.fjord_engine import (
    DATA, FRESH, LOG, ROOT, TEXT, Delay, Evidence, GoBoard, SayuriGTPClient, audit,
    bisectors, closest, digest, discover_sayuri_paths, menu, opening, package, predict,
    spatial, target,
)

PLAN = ROOT / 'analysis/fjord_engine_continue_plan.md'
LOCK = 'fb2de6434b86583bb8d79f1991a31a4e1aa585206c8a5c7114dbbb7a062080fe'
CONTENT = 'd40ee4d6344149d939124dab1190023f62a7fd939daae224889f4ee33d260967'
OUTPUT = DATA / 'fjord_engine_continue.json'
TASKS = (2, 5, 1, 4, 3, 0, 2, 5)
AT = (8, 16, 32, 48)


def content(row: dict) -> str:
    """A repeated live run must match every non-runtime field, including all GTP actions.

    Parent pointers are checked independently against the exact local file at each step.
    """
    data = {k: v for k, v in row.items() if not k.endswith('seconds') and k != 'old'}
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def field(b: GoBoard, delay: Delay, model: tuple) -> np.ndarray | None:
    x, valid = spatial(b, delay)
    if not valid.any():
        # No reference is possible. In the autonomous tail only a pass is legal.
        return None
    return predict(model[0], x, valid, model[1])


def activate(margins: np.ndarray, q: np.ndarray | None) -> Evidence:
    """Read an archived joint distribution, without modifying the original snapshot."""
    s = Evidence(margins)
    if q is not None:
        s.joint = q.copy()
        if s.joint.sum(1).max() >= .97:
            s.stop = 0
    return s


def reconstruct(seed: int, row: dict, model: tuple, raw: dict) -> tuple:
    """Recover E22 auto state from its signed binary receipts, never its target log."""
    archive = []
    prior = None
    paid = 0
    for phase, old in enumerate(row['students']['auto']):
        order, margins = audit(seed, phase, raw)
        s = Evidence(margins, prior)
        for j, flag in enumerate(old['paid']):
            b, delay, r = opening(seed*1000 + 100*phase + j, phase)
            pair, slot = menu(b, r, 2), order.index(r.randrange(2))
            near = field(b, delay, model) @ bisectors(np.array([pair]))[0]
            _, buy, _ = s.offer(near.clip(0., 1.), slot, None)
            if flag != buy:
                raise ValueError('Historical payment mismatch')
            s.settle(bool(old['success'][j]) if buy else None)
        archive.append(s.joint.copy())
        prior = s
        paid += s.paid
    return archive, paid


def auto_move(b: GoBoard, visits: np.ndarray, proxy: np.ndarray | None) -> int:
    """Choose among legal stones, skipping eyes or self-atari except for captures."""
    best = -np.inf
    result = 100
    for a in range(100):
        if b.board[a] or visits[a] >= 2:
            continue
        try:
            candidate, captures, liberties = b._simulate_stone(a)
        except ValueError:
            continue
        if (tuple(candidate), -b.to_play) in b.position_history:
            continue
        if not captures and (liberties == 1 or all(b.board[n] == b.to_play for n in b._neighbors(a))):
            continue
        score = (proxy[a] if proxy is not None else
                 100.*captures + min(liberties, 5) +
                 .25*sum(b.board[n] == -b.to_play for n in b._neighbors(a)))
        if score > best:
            result, best = a, score
    return result


def game(seed: int, index: int, mode: str, cache: list, model: tuple, raw: dict,
         judge, replay: list | None = None) -> dict:
    phase = TASKS[index]
    order, margins = audit(seed, phase, raw)
    student = activate(margins, cache[phase] if mode == 'reuse' else None)
    cold = Evidence(margins)
    b, d, _ = opening(24000000 + 10*(seed-FRESH[0]) + index, 0)
    visits = np.zeros(100, dtype=int)
    log = []
    while not b.game_over:
        turn = len(b.move_history)
        plan = field(b, d, model) if b.to_play == 1 else None
        if turn in AT:
            r = random.Random(25200000 + seed*100 + index*10 + AT.index(turn))
            pair, original = menu(b, r, 2), r.randrange(2)
            slot = order.index(original)
            near = (plan @ bisectors(np.array([pair]))[0]).clip(0., 1.)
            force = turn == AT[-1] and student.paid == 0 and student.stop is None
            action, buy, _ = student.offer(near, slot, True if force else None)
            shadow, _, _ = cold.offer(near, slot, buy)
            original_position = b.copy()
            chosen = pair[action]
            b.play(chosen)
            d.push(chosen)
            # Both answers AND the actual move are committed before asking Sayuri.
            ref = target(judge, original_position) if replay is None else replay[len(log)]['ref']
            answer = closest([ref], pair, 0) ^ original
            ok = bool(action == answer)
            other = bool(shadow == answer)
            student.settle(ok if buy else None)
            cold.settle(other if buy else None)
            log.append(dict(move=turn+1, pair=pair, slot=slot, action=action, buy=buy,
                            ref=ref, correct=ok, cold=other))
        else:
            a = auto_move(b, visits, plan[2] if plan is not None else None)
            b.play(a)
            if a != 100:
                d.push(a)
                visits[a] += 1
        if len(b.move_history) > 420:
            raise ArithmeticError('Failure of the finite visit budget')
    if len(log) != 4 or b.move_history[-2:] != [100, 100] or student.paid != cold.paid:
        raise ArithmeticError('Missing intervention, billing error or invalid ending')
    if mode == 'reuse':
        cache[phase] = student.joint.copy()
    return dict(events=log, moves=b.move_history, score=b.score()['margin_black'])


def run(args: tuple) -> tuple:
    rank, model, past = args
    records = {}
    raw = json.loads(TEXT.read_text())['margins']
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as e:
        for seed in FRESH[rank::2]:
            snapshots, cost = reconstruct(seed, past[str(seed)], model, raw)
            cache = [q.copy() for q in snapshots]
            control = [q.copy() for q in snapshots]
            pairs = []
            for index in range(len(TASKS)):
                pairs.append({name: game(seed, index, name, cache, model, raw, e)
                              for name in ('reuse', 'cold')})
            if any(not np.array_equal(a, b) for a, b in zip(snapshots, control)):
                raise ValueError('Archived knowledge changed')
            records[str(seed)] = dict(past=cost, games=pairs)
            print('finished both paths', seed, flush=True)
    return rank, records


def check_game(record: dict) -> None:
    """Independently reconstruct a complete legal trajectory and all binary verdicts."""
    b = GoBoard(10)
    for turn, a in enumerate(record['moves']):
        if b.game_over or not b.is_legal(a):
            raise ValueError('Illegal move')
        if turn in AT:
            t = record['events'][AT.index(turn)]
            if (not b.is_legal(t['ref']) or not all(b.is_legal(x) for x in t['pair'])
                    or t['pair'][t['action']] != a):
                raise ValueError('Event disagrees with the game')
        b.play(a)
    if not b.game_over or b.score()['margin_black'] != record['score']:
        raise ValueError('Scoring failure')


def report(rows: dict) -> dict:
    by_mode = {}
    count = 0
    for mode in ('reuse', 'cold'):
        by_student = []
        for seed in FRESH:
            cases = []
            for entry in rows[str(seed)]['games']:
                record = entry[mode]
                check_game(record)
                e = record['events']
                cases.append([sum(x['correct'] for x in e)/4, sum(x['cold'] for x in e)/4,
                              sum(x['buy'] for x in e), len(record['moves']),
                              int(record['score'] > 0), record['score']])
                count += 1
            by_student.append(cases)
        by_mode[mode] = np.asarray(by_student)
    labels = ('accuracy', 'shadow', 'fees', 'length', 'wins', 'area')
    rng = np.random.default_rng(22178)
    w = rng.multinomial(len(FRESH), np.ones(len(FRESH))/len(FRESH), 10000)/len(FRESH)
    def interval(x: np.ndarray) -> list:
        return [x.mean(), *np.quantile(w @ x.mean(1), [.025, .975])]
    main, reset = by_mode['reuse'], by_mode['cold']
    prior = sum(v['past'] for v in rows.values())
    summary = dict(games=count, new_queries=count*4, past=prior,
                   matched=interval(main[:, :, 0]-main[:, :, 1]),
                   purchase_gap=interval(main[:, :, 2]-reset[:, :, 2]))
    for name, x in by_mode.items():
        summary[name] = dict(intervals={k: interval(x[:, :, j]) for j, k in enumerate(labels)},
                             stages={k: x[:, :, j].mean(0).tolist() for j, k in enumerate(labels)},
                             paid=int(x[:, :, 2].sum()), won=int(x[:, :, 4].sum()),
                             length_bounds=[int(x[:, :, 3].min()), int(x[:, :, 3].max())])
    summary['paired'] = {k: interval(main[:, :, j]-reset[:, :, j]) for j, k in enumerate(labels)}
    return summary


def main() -> None:
    old = json.loads(LOG.read_text())
    if digest(PLAN) != LOCK or content(old) != CONTENT:
        raise ValueError('Continuation protocol or actions changed')
    models, hashes = package()
    if old['model'] != hashes:
        raise ValueError('Spatial policy changed')
    rows = {}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for _, updates in pool.map(run, [(k, models['rich'], old['activities']) for k in range(2)]):
            rows.update(updates)
    summary = report(rows)
    out = dict(plan=LOCK, old=digest(LOG), weights=hashes['rich'], summary=summary,
               learners=rows, seconds=perf_counter()-start)
    OUTPUT.write_text(json.dumps(out, separators=(',', ':'), allow_nan=False)+'\n')
    print(summary['reuse']['intervals'], summary['cold']['intervals'], summary['paired'], summary['matched'])


if __name__ == '__main__':
    main()
