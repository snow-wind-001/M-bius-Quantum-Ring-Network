"""Engine B. Verify adaptive cost, rank calls, independent movements and paired outcomes."""
from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np

from analysis.pier_engine_check import M
from experiments import cove_engine_query as sim, cove_engine_score as first, pier_engine_score as old
from experiments.arc_engine_score import interval
from experiments.dune_engine import AT, DATA, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.cove_engine import Student
from mqr.studies.cove_engine_query import Query
from mqr.studies.pier_engine import inputs
from mqr.studies.reef_engine import Delay, GoBoard

OUT = DATA / 'cove_engine_query.json'


def alternate(query: Query, x: np.ndarray) -> float:
    """Independent 16x16 determinant via the comparison graph and Sylvester's identity."""
    u = 2. * (M @ (x @ query.student.w))
    weights = 1. / (480. * np.cosh(u) ** 2)
    laplacian = (M.T * weights) @ M
    a = x @ query.z
    gram = a @ np.linalg.solve(query.h, a.T)
    sign, logdet = np.linalg.slogdet(np.eye(len(x)) + laplacian @ gram)
    require(sign == 1., 'determinant')
    return float(logdet)


def fit(seed: int, stream: dict, price: float) -> tuple:
    """Reconstruct every pre-update decision and check price and payment before any update."""
    src = {'paths': {'common': stream['paths']['common']}, 'order': stream['order']}
    paths, positions = old.views(seed, src)
    source = Student()
    primary = []
    for item in paths['common']:
        answer, _ = old.point(source, item, True)
        if item[0] == 6:
            primary.append(answer)
    require(source.updates == 24 and len(primary) == 8, 'source budget')
    result = {}
    for mode in sim.LIVE:
        model, query = sim.make(source, seed, mode)
        sample = set()
        if mode == 'random':
            n = result['ask']['costs'][-1]
            sample = set(random.Random(3830000 + seed).sample(range(24), n))
        checkpoints = [source.w.copy()]
        costs = [0]
        audit = [primary, [], []]
        steps, errors = [], []
        for j, game in enumerate(stream['paths'][mode], 14):
            require(game['history'][-2:] == [100, 100] and j == game['j'], 'finished game')
            task, domain, review = sim.history.teacher.lesson(seed, j, sim.history.order(seed))
            require((task, domain, review) == (game['task'], game['domain'], game['review']), 'role')
            b, delay = GoBoard(10), Delay(8)
            for t, move in enumerate(game['history'][:49]):
                if t in AT:
                    k = AT.index(t)
                    e = game['events'][k]
                    points = e['choices']
                    rng = random.Random(1122000000 + 1000 * seed + 10 * j + k)
                    require(points == sim.menu(b, rng, 16) and move == points[e['pick']], 'played move')
                    positions.add(tuple(b.board))
                    views = inputs(b, delay, points)
                    opportunity = sim.history.paid(j, k, 'full')
                    if opportunity and query is not None:
                        gain = alternate(query, views[task - 1])
                        errors.append(abs(gain - e['gain']))
                        buy = gain >= price
                    else:
                        require(e['gain'] is None, 'unexpected decision')
                        buy = opportunity and (k >= 4 if mode == 'half' else
                                               (j - 14) * 4 + k // 2 in sample)
                    require(e['buy'] == buy and (e['ranks'] is not None) == (buy or review),
                            'receipt mismatch')
                    answer, step = old.point(model, (j, task, e, views), True)
                    if buy:
                        steps.append(step)
                        if query is not None:
                            query.refresh()
                    if review:
                        audit[j - 19].append(answer)
                    if opportunity:
                        checkpoints.append(model.w.copy())
                        costs.append(model.updates)
                b.play(move)
                delay.push(move)
        require(len(costs) == 25 and len(steps) == costs[-1] and
                all(len(a) == 8 for a in audit), 'budget')
        require(max(errors, default=0.) < 1.e-9, 'independent log determinant')
        result[mode] = dict(w=np.stack(checkpoints), old=.5 * (np.stack(checkpoints) + source.w),
                            audit=audit, costs=costs, steps=steps,
                            logdet_error=max(errors, default=0.), drift=model.drift,
                            iterations=sum(model.iterations), backtracked=sum(k > 0 for k in model.backtracks),
                            peak=model.peak, extra=query.size() if query else 0)
    require(result['ask']['costs'][-1] == result['random']['costs'][-1], 'cost matching')
    return result, positions


def earlier() -> set:
    ids = first.prior_boards()
    raw = json.loads(sim.first.OUT.read_text())
    for group in raw['tests'].values():
        for e in group:
            ids.update(old.board_keys(e['history'], (len(e['history']),)))
    for s in raw['streams'].values():
        for branch in s['paths'].values():
            for g in branch:
                ids.update(old.board_keys(g['history'], AT))
    return ids


def paid_times(indices: np.ndarray, costs: list) -> np.ndarray:
    """Translate opportunity counts to cumulative purchases. Preserve 25 as failure."""
    require(len(costs) == 25 and costs[0] == 0, 'cost path')
    return np.asarray([*costs, 25])[indices]


def metrics(rows: list, orders: np.ndarray, exam: old.Exam, users: np.ndarray) -> tuple:
    metrics_by_person, trials = {}, []
    for row, order in zip(rows, orders, strict=True):
        item = exam.score(row, order, 'main')
        costs = row['costs']
        item['cost'] = np.full(len(users), costs[-1])
        for k in ('n80', 'stable'):
            idx = item[k]
            item[k + '_opportunity'] = idx
            item[k] = paid_times(idx, costs)
        record = dict(target=int(order[1]), costs=costs)
        for k, v in item.items():
            if isinstance(v, list):
                record[k] = v
            else:
                metrics_by_person.setdefault(k, []).append(v)
                record[k] = v[0].item()
        trials.append(record)
    out = {}
    for k, vs in metrics_by_person.items():
        y = np.stack(vs, 1)
        out[k] = (users * y).sum(1)
        if k in ('cost', 'early', 'end', 'gain', 'worst', 'stable', 'held'):
            for t, name in enumerate(('point', 'neighbor'), 1):
                ix = orders[:, 1] == t
                out[name + '_' + k] = 2 * (users[:, ix] * y[:, ix]).sum(1)
    info = {}
    for i, key in enumerate(('source', 'target', 'recall')):
        ans = np.array([row['audit'][i] for row in rows])
        out['audit_' + key] = (users @ (ans == 1).sum(1)) / (users @ (ans != 0).sum(1))
        info[key] = [int((ans == 1).sum()), int((ans != 0).sum())]
    moves = [v for r in rows for v in r['steps']]
    info.update(updates=len(moves), effective=sum(v > 0. for v in moves),
                step=float(np.mean(moves)) if moves else None, peak=max(r['peak'] for r in rows),
                extra=max(r['extra'] for r in rows), drift=max(r['drift'] for r in rows),
                logdet_error=max(r['logdet_error'] for r in rows),
                iterations=sum(r['iterations'] for r in rows), backtracked=sum(r['backtracked'] for r in rows))
    return out, trials, info


def gates(diff: dict, estimates: dict) -> dict:
    return {k: diff[k]['cost'][2] < 0. and diff[k]['end'][1] > -.01 and
            diff[k]['worst'][2] < .005 and estimates['ask']['gain'][1] > 0.
            for k in ('half', 'reset')} | {'selection': diff['random']['end'][1] > 0.}


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    require(raw['inputs'] == sim.manifest() and sim.N == sim.old.N, 'archive mismatch')
    streams = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    orders = np.array([s['order'] for s in streams])
    rows = {a: [] for a in sim.LIVE}
    live = set()
    for seed, stream in zip(sim.SEEDS, streams, strict=True):
        entries, boards = fit(seed, stream, raw['price'])
        for arm in rows:
            rows[arm].append(entries[arm])
        live.update(boards)
    users, _, cases = first.draws(orders)
    exam = old.Exam(raw['tests'], cases)
    prior = earlier()
    require(len(exam.boards) == 3 * sim.N and not exam.boards & (live | prior), 'reused board')
    code = [Path(__file__), Path(old.__file__), Path(first.__file__)]
    result = dict(raw=digest(sim.OUT), code={p.name: digest(p) for p in code}, seeds=sim.SEEDS,
                  orders=orders.tolist(), price=raw['price'], seconds=raw['seconds'], replicates=first.B,
                  live=len(live), held=len(exam.boards), prior=len(prior), strict=exam.denom[:, 0].tolist(),
                  opposite=int(exam.opp.sum()), agree=int(exam.agree.sum()), games={},
                  estimates={}, details={}, trials={}, difference={})
    for mode in ('common', *sim.LIVE):
        games = [g for s in streams for g in s['paths'][mode]]
        events = [e for g in games for e in g['events']]
        paid = sum(e['buy'] for e in events)
        audit = sum(g['review'] for g in games) * 8
        result['games'][mode] = dict(complete=len(games), black=sum(g['score'] > 0 for g in games),
                                     paid=paid, audit=audit, skipped=len(events) - paid - audit)
    for arm, group in rows.items():
        values, trials, info = metrics(group, orders, exam, users)
        require(info['updates'] == result['games'][arm]['paid'], 'payments')
        result['details'][arm] = info
        result['estimates'][arm] = {k: interval(v) for k, v in values.items()}
        result['trials'][arm] = trials
        if arm == 'ask':
            primary = values
        else:
            result['difference'][arm] = {k: interval(primary[k] - v) for k, v in values.items()}
        print(arm, *[interval(values[k]) for k in ('cost', 'end', 'worst')], flush=True)
    result['passed'] = gates(result['difference'], result['estimates'])
    save(OUT, result)
    print(result['passed'])


if __name__ == '__main__':
    main()
