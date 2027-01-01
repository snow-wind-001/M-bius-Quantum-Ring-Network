"""Post-training E23 audits. Answer keys never enter a training transaction."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_scale import replay
from experiments.fjord_scale import Lesson
from experiments.inlet_scale import (CONTROL, CROSS, FROZEN, MAIN, OUT, PLAN, ROOT, SEEDS,
                                     STAGES, SWAPS, course)
from experiments.keel_play import closest
from mqr.studies.fjord_scale import ALL, BANDS, STEPS, State, response
from mqr.studies.fjord_scale_return import local_masses
from mqr.studies.inlet_scale import prior
from mqr.studies.inlet_scale_study import Student, alternative

PROTOCOL = ROOT/'analysis/inlet_scale_audit_plan.md'
TARGET = ROOT/'analysis/results/inlet_scale_audit.json'
NEIGHBORS = {0: (1, 10), 99: (89, 98), 9: (8, 19), 90: (80, 91)}


def hidden_cube(task: Lesson, rng: random.Random) -> tuple:
    """Long branch changes exactly one raw move. The later common moves remove it."""
    a, b, c = task.lags
    reserved = {a, b, c}
    partners = []
    for lag, band in zip((a, b), BANDS):
        partner = rng.choice([j for j in band if j != lag and j % 2 == lag % 2])
        reserved.add(partner)
        partners.append(partner)
    capture = rng.sample([j for j in range(c) if j not in reserved and j % 2 != c % 2], 4)
    corners = rng.choice(((0, 99), (9, 90)))
    arms = NEIGHBORS[corners[0]]+NEIGHBORS[corners[1]]
    parity = sum(divmod(corners[0], 10)) % 2
    def clear(point):
        x, y = divmod(point, 10)
        return ((x+y) % 2 == parity and
                all(abs(x-k//10)+abs(y-k % 10) > 1 for k in arms))
    pool = [p for p in range(100) if clear(p)]
    for _ in range(200):
        pair = tuple(rng.sample(pool, 2))
        if closest([corners[0]], pair, 0) == closest([corners[1]], pair, 0):
            continue
        sides = [[], []]
        for point in pool:
            if point not in pair:
                sides[closest([point], pair, 0)].append(point)
        if min(map(len, sides)) >= 2:
            break
    else:
        raise ArithmeticError('No opposite menu')
    near, far = [rng.sample(points, 2) for points in sides]
    remaining = rng.sample([j for j in pool if j not in pair and j not in near+far], 23)
    base = [None if j in reserved or j in capture else remaining.pop() for j in range(31, -1, -1)]
    for j, value in zip(capture, arms):
        base[31-j] = value
    histories = []
    for i in range(8):
        h = base.copy()
        h[31-c] = corners[i//4]
        for bit, (j, k) in enumerate(zip((a, b), partners)):
            two = near[bit], far[bit]
            if (i >> bit) & 1:
                two = two[::-1]
            h[31-j], h[31-k] = two
        histories.append(h)
    return histories, pair


def check_cube(t: Lesson, histories: list, pair: tuple) -> list:
    trials = []
    board_key = None
    for i, h in enumerate(histories):
        board = replay(h)
        state = board.position_key(), board.legal_moves()
        if board_key is None:
            board_key = state
        if state != board_key or board.board.count(0) != 69 or any(j not in state[1] for j in pair):
            raise AssertionError('Leaked position, captures or legality')
        if i >= 4:
            changes = [k for k in range(32) if histories[i-4][k] != h[k]]
            if changes != [31-t.lags[2]]:
                raise AssertionError('More than one difference for the delayed intervention')
        bank = State(32)
        bank.start()
        for point in h:
            bank.observe(point)
        votes = bank.votes(pair)
        y = t.answer(h, pair)
        if response(t.code(), votes) != y or (i and (y ^ trials[0][1]) != i.bit_count() % 2):
            raise AssertionError('Unbalanced interventions')
        trials.append((votes, y))
    return trials


def held_scores(seed: int, tasks: list, methods: dict) -> dict:
    """Recreate only the deployed frozen maps and test the actual sequential inference API."""
    agents = {m: Student(m) for m in MAIN}
    counts = {m: Counter() for m in MAIN}
    digest = sha256()
    for m, agent in agents.items():
        agent.routes = {r['name']: r['code'] for r in methods[m]['ledger']}
        agent._resize('restore', agent.base, '-')
    for index, t in enumerate(tasks):
        rng = random.Random(seed*555121+index)
        perfect = Counter()
        for _ in range(2):
            histories, pair = hidden_cube(t, rng)
            trials = check_cube(t, histories, pair)
            hits = Counter()
            for h, (bits, answer) in zip(histories, trials):
                digest.update(bytes([*h, *pair, answer]))
                for m, p in agents.items():
                    p.active = None
                    p.start()
                    for point in h:
                        p.observe(point)
                    d = p.offer(t.key, pair)
                    if d.buy or d.cold or d.choice != p.diagnostic(t.key, bits):
                        raise AssertionError('A dormant action could not be restored')
                    hits[m] += int(d.choice == answer)
                    p.settle(None)
                    p.events.clear()
            for m in MAIN:
                counts[m]['single'] += hits[m]
                counts[m]['cube'] += int(hits[m] == 8)
                perfect[m] += int(hits[m] == 8)
        for m in MAIN:
            counts[m]['both'] += int(perfect[m] == 2)
    return dict(counts=counts, trace=digest.hexdigest())


def verify(tasks: list, ordinary: list, row: dict) -> None:
    for collection in (tasks, ordinary):
        if len({t.lags for t in collection}) != 66:
            raise AssertionError('Repeated composition')
    for i, (a, b) in enumerate(zip(tasks, ordinary)):
        if (a.key, a.sign) != (b.key, b.sign) or (a.lags != b.lags) != (i in CROSS):
            raise AssertionError('Failed pairing')
        if i not in CROSS and row['bridge']['panels'][a.key] != row['ordinary']['panels'][a.key]:
            raise AssertionError('Different held-out checks')
    for i in SWAPS:
        for j in range(3):
            a = sorted(t.lags[j] for t in tasks[i:i+2])
            b = sorted(t.lags[j] for t in ordinary[i:i+2])
            if a != b:
                raise AssertionError('Unmatched address frequencies')
    for w, curriculum in (('bridge', tasks), ('ordinary', ordinary)):
        for method in row[w]['methods'].values():
            ledger = method['ledger']
            if len(ledger) != 66 or sum(r['paid'] for r in ledger) != method['summary']['paid']:
                raise AssertionError('Inconsistent receipts')
            for record, t in zip(ledger, curriculum):
                if record['name'] != t.key or record['target'] != t.code():
                    raise AssertionError('Label mismatch')
                if record['n80'] != (record['paid'] if record['joint'] >= .8 else STEPS+1):
                    raise AssertionError('Invalid treatment of failures')
                if record['code'] is not None:
                    if record['log_e'] < np.log(64.) or record['gain'] < 2:
                        raise AssertionError('Absolute admission criterion violated')
                    if record['code'] >= 64 and record['relative'] < 2:
                        raise AssertionError('A triple did not beat the precommitted atom')


def inspect_edge(tasks: list, ordinary: list, methods: dict) -> dict:
    """Insert one edge in two counterfactual copies. The student never sees this audit."""
    where = [tasks[i].code()//2 for i in STAGES['after']]
    def log_probs(saved):
        old = local_masses(ALL, saved, 'transfer').reshape(-1, 2).sum(1)
        shapes = {s//2 for s in saved}
        distributions = dict(soft=prior(shapes), hard=old, matched=alternative(shapes, 'matched'))
        return {m: float(np.mean(np.log(v[where]))) for m, v in distributions.items()}
    result = {}
    for donor in CONTROL:
        snapshot = {t['code'] for t in methods[donor]['ledger'][:20] if t['code'] is not None}
        left = log_probs(snapshot | {tasks[20].code()})
        right = log_probs(snapshot | {ordinary[20].code()})
        result[donor] = {m: left[m]-right[m] for m in CONTROL}
    return result


def main() -> None:
    raw = json.loads(OUT.read_bytes())
    for key, path in (('plan', PLAN), ('prior', FROZEN)):
        if sha256(path.read_bytes()).hexdigest() != raw[key]:
            raise AssertionError('Protocol mismatch')
    rows = {}
    for seed in SEEDS:
        row = raw['rows'][str(seed)]
        tasks = course(seed)[0]
        ordinary = course(seed, bridge=False)[0]
        verify(tasks, ordinary, row)
        methods = row['bridge']['methods']
        rows[seed] = dict(held=held_scores(seed, tasks, methods),
                          edge=inspect_edge(tasks, ordinary, methods))
        print(seed, rows[seed]['held']['counts']['soft']['both'], flush=True)
    edge = {source: {m: paired([r['edge'][source][m] for r in rows.values()]) for m in CONTROL}
            for source in CONTROL}
    held = {m: dict(sum((r['held']['counts'][m] for r in rows.values()), Counter())) for m in MAIN}
    report = dict(protocol=sha256(PROTOCOL.read_bytes()).hexdigest(),
                  experiment=sha256(OUT.read_bytes()).hexdigest(), edge=edge, held=held, rows=rows)
    TARGET.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

