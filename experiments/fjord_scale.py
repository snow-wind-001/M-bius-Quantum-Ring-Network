"""E22. Opaque cross-depth compositions on paired, fully terminated Go interactions."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_scale import POSITIONS, replay
from experiments.keel_play import closest, menu
from experiments.shore_go import complete, prefix
from mqr.studies.fjord_scale import (ARMS, BANDS, STEPS, Learner, State, code_for,
                                     response)

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/fjord_scale_plan.md'
OUT = ROOT/'analysis/results/fjord_scale.json'
SEEDS = range(22601, 22633)
SIZES = dict(A=9, X=18, U=4, R=3, N=2)


@dataclass(frozen=True)
class Lesson:
    """Evaluator-private. Nothing but name, raw moves and menu goes to the student."""
    key: str
    group: str
    lags: tuple[int, ...]
    sign: int

    def answer(self, h: list[int], pair: tuple[int, int]) -> int:
        if not self.lags:
            raise ValueError('Noisy name has no fixed answer')
        votes = [closest(h, pair, lag) for lag in self.lags]
        return (self.sign + sum(votes)) % 2

    def code(self) -> int | None:
        return code_for(self.lags, self.sign) if self.lags else None


def school(seed: int) -> tuple:
    rng = random.Random(seed*110819)
    words = [f't{j:02d}' for j in range(sum(SIZES.values()))]
    rng.shuffle(words)
    def lesson(g, lags, sign=None):
        return Lesson(words.pop(), g, lags, rng.randrange(2) if sign is None else sign)
    roles = [rng.sample(band, 3) for band in BANDS]
    others = [sorted(set(band).difference(known)) for band, known in zip(BANDS, roles)]
    source = [lesson('A', (j,)) for role in roles for j in role]
    rng.shuffle(source)
    x = [lesson('X', lags) for lags in rng.sample(list(product(*roles)), SIZES['X'])]
    u = [lesson('U', lags) for lags in rng.sample(list(product(*others)), SIZES['U'])]
    r = [lesson('R', a.lags, a.sign) for a in rng.sample(source, SIZES['R'])]
    n = [lesson('N', (), 0) for _ in range(SIZES['N'])]
    known = source + x + u + r
    blocks, previous = [], []
    for t in known + n:
        blocks.append(('new', [t]*STEPS))
        if t.group in ('X', 'U'):
            if previous:
                blocks.append(('return', [rng.choice(previous)]*2))
            previous.append(t)
    blocks.append(('mix', rng.sample(known, len(known)) + rng.sample(known, len(known))))
    return known, blocks


def cube(t: Lesson, rng: random.Random) -> tuple:
    """Independent same-colour swaps within bands, board and full menu fixed."""
    partners = []
    for lag in t.lags:
        band = next(b for b in BANDS if lag in b)
        partners.append(rng.choice([i for i in band if i != lag and i % 2 == lag % 2]))
    n = len(partners)
    if not n:
        raise ValueError('No intervention for independent noise')
    while True:
        pair = tuple(rng.sample(POSITIONS, 2))
        votes = [[], []]
        for p in POSITIONS:
            if p not in pair:
                votes[closest([p], pair, 0)].append(p)
        if min(map(len, votes)) >= n:
            break
    low, high = (rng.sample(v, n) for v in votes)
    rest = rng.sample([p for p in POSITIONS if p not in pair and p not in low+high], 32-2*n)
    excluded = set(t.lags).union(partners)
    base = [None if i in excluded else rest.pop() for i in range(31, -1, -1)]
    histories = []
    for bits in range(1 << n):
        h = base.copy()
        for j, (lag, partner) in enumerate(zip(t.lags, partners)):
            pair_of_moves = low[j], high[j]
            if (bits >> j) & 1:
                pair_of_moves = pair_of_moves[::-1]
            h[31-lag], h[31-partner] = pair_of_moves
        histories.append(h)
    return histories, pair


def panel(t: Lesson, seed: int, n: int = 8) -> tuple:
    rng, rows = random.Random(seed), []
    digest = sha256()
    for _ in range(n):
        histories, pair = cube(t, rng)
        base, group = None, []
        for i, h in enumerate(histories):
            board = replay(h)
            mark = board.position_key(), board.legal_moves()
            base = mark if base is None else base
            if mark != base or any(k not in mark[1] for k in pair) or board.board.count(0) != 68:
                raise AssertionError('Board or action leakage')
            memory = State(32)
            memory.start()
            for p in h:
                memory.observe(p)
            bits = memory.votes(pair)
            answer = t.answer(h, pair)
            if answer != response(t.code(), bits) or answer != (t.sign ^ (i.bit_count() % 2)):
                raise AssertionError('Disagreement with independent teacher')
            group.append((bits, answer))
            digest.update(bytes([*h, *pair, answer]))
        if len(t.lags) == 3:
            if any(histories[j][-16:] != histories[j+4][-16:] for j in range(4)):
                raise AssertionError('The delayed bit leaked into the suffix')
            if any(sum(response(k, v) == y for v, y in group) != 4 for k in range(64)):
                raise AssertionError('A single-address shortcut exists')
        rows.append(group)
    return rows, digest.hexdigest()


def exam(p: Learner, key: str, groups: list) -> tuple[float, float]:
    ok = [[p.diagnostic(key, v) == y for v, y in g] for g in groups]
    return sum(map(sum, ok))/(len(ok)*len(ok[0])), sum(map(all, ok))/len(ok)


def resident(p: Learner) -> int:
    """Approximate sampled reachable bytes. Includes a pending ballot, excludes instrumentation."""
    seen = set()
    def size(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        s = sys.getsizeof(x)
        if isinstance(x, dict):
            return s + sum(size(k)+size(v) for k, v in x.items())
        if isinstance(x, (list, tuple)):
            return s + sum(map(size, x))
        if hasattr(x, '__dict__'):
            return s + size(vars(x))
        return s
    return size({k: v for k, v in vars(p).items() if k not in ('events', 'cost')})


def included(m: str, phase: str, lesson: Lesson) -> bool:
    if m == 'restart':
        return phase == 'new' and lesson.group in ('X', 'U')
    if m == 'fresh':
        return phase != 'mix' and lesson.group in ('X', 'U')
    return True


def audit(p: Learner, seals: dict, panels: dict, q: Counter) -> None:
    """Check every route after a capacity change. A serviceable immutable code has fixed outputs."""
    for key, (code, reference) in seals.items():
        if p.routes[key] != code:
            raise AssertionError('A protected policy was overwritten')
        if not p.can_serve(code):
            new = exam(p, key, panels[key][0])[1]
            q['loss'] = max(q['loss'], reference-new)
            q['affected'] += 1
        q['checks'] += 1


def aggregate(p: Learner, q: Counter, ledger: list, sizes: dict = SIZES) -> dict:
    d = p.cost
    n = d['games']
    summary = dict(games=n, online=q['good']/n, paid=d['paid'], labels=d['paid']/n,
                   black=q['black']/n, loss=q['loss'], affected=q['affected'], checks=q['checks'],
                   slots=d['slots']/n, pins=d['pins']/n, peak=d['peak'], shadow=d['shadow']/n,
                   writes=d['writes']/n, solver=d['solver']/n, solver_peak=d['solver_peak'],
                   votes=d['votes']/n, evaluations=d['evaluations']/n, memory_peak=q['peak'],
                   memory_end=resident(p), predict_us=q['predict']*1.e6/n, settle_us=q['settle']*1.e6/n,
                   micros=(q['predict']+q['settle'])*1.e6/n, paid_game_us=q['paid_time']*1.e6/d['paid'],
                   unpaid_game_us=q['free_time']*1.e6/(n-d['paid']) if n > d['paid'] else 0.)
    for op in ('scan', 'wake', 'expand', 'reuse', 'freeze', 'readout', 'missing', 'sleep'):
        summary[op] = d[op]
    for phase in ('return', 'cold', 'mix'):
        if q[phase]:
            summary[phase] = q[phase+'_hits']/q[phase]
    for g, count in sizes.items():
        tasks = [r for r in ledger if r['group'] == g]
        if not tasks:
            continue
        if len(tasks) != count:
            raise AssertionError('Incomplete instruction stream')
        summary[g+'_paid'] = sum(t['paid'] for t in tasks)/count
        summary[g+'_online'] = q[g]/(count*STEPS)
        for decision in ('freeze', 'reuse', 'expand', 'readout'):
            summary[g+'_'+decision] = sum(t['decision'] == decision for t in tasks)/count
        if g == 'N':
            continue
        for key in ('n80', 'joint', 'single'):
            summary[g+'_'+key] = sum(t[key] for t in tasks)/count
        summary[g+'_exact'] = sum(t['code'] == t['target'] for t in tasks)/count
        summary[g+'_miss'] = sum(t['n80'] > STEPS for t in tasks)
        for cap in (16, 20, 24, 32, 40, 48):
            summary[f'{g}_at{cap}'] = sum(t['n80'] <= cap for t in tasks)/count
        if g == 'X':
            for name, block in (('first', tasks[:1]), ('early', tasks[:3]),
                                ('middle', tasks[3:9]), ('late', tasks[9:])):
                summary[name] = sum(t['n80'] for t in block)/len(block)
            summary['X_total'] = sum(t['paid'] for t in ledger if t['group'] in ('X', 'A'))
    return summary


def run(seed: int, *, modes: tuple = ARMS, factory=Learner, curriculum=school,
        sizes: dict = SIZES) -> tuple:
    known, blocks = curriculum(seed)
    panels = {t.key: panel(t, seed*100+i) for i, t in enumerate(known)}
    boards, flips = random.Random(seed*77819), random.Random(seed*88007)
    models = {m: factory(m) for m in modes}
    stats = {m: Counter() for m in modes}
    logs, seals = ({m: [] for m in modes}, {m: {} for m in modes})
    paths = {m: sha256() for m in modes}
    for phase, seq in blocks:
        current = [m for m in modes if included(m, phase, seq[0])]
        if 'restart' in current:
            old = models['restart']
            models['restart'] = factory('restart')
            models['restart'].cost, models['restart'].events = old.cost, old.events
            seals['restart'] = {}
            del old
        for j, t in enumerate(seq):
            base = prefix(boards)
            pair = tuple(menu(base, boards, 2))
            answer = t.answer(base.move_history, pair) if t.lags else flips.randrange(2)
            flip = flips.random() < .06
            reply = boards.getrandbits(64)
            offers, elapsed = {}, {}
            for m in current:
                p = models[m]
                start = perf_counter()
                p.start()
                for point in base.move_history:
                    p.observe(point)
                a = p.offer(t.key, pair)
                elapsed[m] = perf_counter()-start
                offers[m] = a
                stats[m]['predict'] += elapsed[m]
                if j == 0 or (p.events and p.events[-1][0] == p.cost['games']):
                    stats[m]['peak'] = max(stats[m]['peak'], resident(p))
            for m in current:
                p, q, a = models[m], stats[m], offers[m]
                black = pair[a.choice]
                white, margin = complete(base, black, reply)
                correct = a.choice == answer
                previous = len(p.events)
                start = perf_counter()
                report = p.settle(bool(correct ^ flip) if a.buy else None)
                taken = perf_counter()-start
                q['settle'] += taken
                q['paid_time' if a.buy else 'free_time'] += elapsed[m]+taken
                q['good'] += int(correct)
                q['black'] += int(margin > 0.)
                q[phase] += 1
                q[phase+'_hits'] += int(correct)
                if phase == 'new':
                    q[t.group] += int(correct)
                elif phase == 'return' and j == 0:
                    q['cold'] += 1
                    q['cold_hits'] += int(correct)
                if previous != len(p.events):
                    audit(p, seals[m], panels, q)
                if report is not None:
                    if phase != 'new' or report['name'] != t.key:
                        raise AssertionError('A revisited lesson changed')
                    report.update(group=t.group, target=t.code(), ngame=p.cost['games'])
                    if t.lags:
                        single, joint = exam(p, t.key, panels[t.key][0])
                        report.update(single=single, joint=joint,
                                      n80=report['paid'] if joint >= .8 else STEPS+1)
                        if report['code'] is not None:
                            seals[m][t.key] = report['code'], joint
                    logs[m].append(report)
                paths[m].update(bytes([*base.move_history, *pair, black, white, int(a.buy),
                                       int(correct), int(flip)]))
        if phase == 'new' and any(logs[m][-1]['name'] != seq[0].key for m in current):
            raise AssertionError('Unresolved lesson')
    output = {}
    for m, p in models.items():
        output[m] = dict(summary=aggregate(p, stats[m], logs[m], sizes), ledger=logs[m],
                         flow=p.events, trace=paths[m].hexdigest())
    if 'queue' in modes and any(output['transfer'][k] != output['queue'][k] for k in ('trace', 'ledger', 'flow')):
        raise AssertionError('Queue and ring mismatch')
    return seed, dict(methods=output, panels={k: v[1] for k, v in panels.items()})


def summarize(rows: dict) -> dict:
    methods = list(next(iter(rows.values()))['methods'])
    data = {m: [x['methods'][m]['summary'] for x in rows.values()] for m in methods}
    means = {m: {k: np.mean([x[k] for x in group]) for k in group[0]} for m, group in data.items()}
    def contrast(left, right):
        return {k: paired([a[k]-b[k] for a, b in zip(data[left], data[right])])
                for k in sorted(set(means[left]).intersection(means[right]))}
    main = {m: contrast('transfer', m) for m in methods if m != 'transfer'}
    ratios = {}
    for m in ('flat', 'fresh', 'restart'):
        def paired_x(person, method):
            return [t for t in person['methods'][method]['ledger'] if t['group'] == 'X']
        eligible = []
        for row in rows.values():
            for a, b in zip(paired_x(row, 'transfer'), paired_x(row, m)):
                assert a['name'] == b['name']
                if a['n80'] <= STEPS and 0 < b['n80'] <= STEPS:
                    eligible.append(1-a['n80']/b['n80'])
        ratios[m] = dict(both=len(eligible), relative=float(np.mean(eligible)) if eligible else None)
    return dict(plan=sha256(PLAN.read_bytes()).hexdigest(), means=means,
                transfer_minus=main, fixed_minus_plain=contrast('fifo32', 'plain32'),
                g_transfer=ratios, rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = {}
        for seed, result in pool.map(run, SEEDS):
            rows[seed] = result
            print(seed, result['methods']['transfer']['summary']['X_n80'], flush=True)
    OUT.write_text(json.dumps(summarize(rows), allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

