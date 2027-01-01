"""E24. End-only requests for old marked events under a hard within-game byte quota."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_scale import POSITIONS, replay
from experiments.keel_play import closest, menu
from mqr.studies.lagoon_scale import (LIMIT, MODES, PROGRAMS, REQUIRES, Bank, Student,
                                      action, signed)

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/lagoon_scale_plan.md'
OUT = ROOT/'analysis/results/lagoon_scale.json'
SEEDS = range(24601, 24633)
SIZES = dict(A=4, X=6, E=1, Z=2, R=2, N=2)
DELAYS = (32, 38, 46, 52)


@dataclass(frozen=True)
class Task:
    key: str
    group: str
    code: int | None

    def inputs(self) -> tuple:
        c, a, b, _, _ = PROGRAMS[self.code]
        return (a,) if self.code < 32 else (c, a, b)

    def teacher(self, moves: list, tags: list, pair: tuple) -> int:
        """Reference uses the raw history, independent of the student's state."""
        c, a, b, u, v = PROGRAMS[self.code]
        def read(j):
            idx = [i for i, t in enumerate(tags) if t == j//2][j % 2]
            return closest(moves, pair, len(moves)-1-idx)
        return read(b if read(c) ^ u else a) ^ v


def course(seed: int) -> list:
    rng = random.Random(seed*94139)
    names = rng.sample(range(17), 17)
    marks = rng.sample(range(8), 5)
    def task(g, code):
        return Task(f'm{names.pop():02d}', g, code)
    def gate(g, tags):
        c, a, b = tags
        a, b = sorted((a, b))
        event = tuple(2*j+rng.randrange(2) for j in (c, a, b))
        return task(g, PROGRAMS.index((*event, rng.randrange(2), rng.randrange(2))))
    first = [task('A', 4*j+rng.randrange(4)) for j in marks[:4]]
    pool = [(c, a, b) for c in marks[:4] for a in marks[:4] for b in marks[:4]
            if a < b and c not in (a, b)]
    cross = [gate('X', tags) for tags in rng.sample(pool, 6)]
    extra = [task('E', 4*marks[4]+rng.randrange(4))]
    old = rng.sample(marks[:4], 4)
    fifth = [gate('Z', (marks[4], old[0], old[1])), gate('Z', (old[2], marks[4], old[3]))]
    alias = [task('R', q.code) for q in rng.sample(first, 2)]
    noise = [task('N', None) for _ in range(2)]
    return first+cross+extra+fifth+alias+noise


def schedule(tasks: list, seed: int) -> list:
    rng = random.Random(seed*73581)
    previous, blocks = [], []
    for t in tasks:
        blocks.append(('new', [t]*LIMIT))
        if t.code is not None:
            if previous:
                blocks.append(('return', [rng.choice(previous)]*2))
            previous.append(t)
    blocks.append(('mix', [q for _ in range(4) for q in rng.sample(previous, len(previous))]))
    return blocks


def opening(rng: random.Random) -> tuple:
    """Checkerboard opening followed by a variable unmarked legal continuation."""
    while True:
        board = replay(rng.sample(POSITIONS, 32))
        tags = [8]*32
        positions = rng.sample(range(0, 32, 2), 8)+rng.sample(range(1, 32, 2), 8)
        rng.shuffle(positions)
        for i, pos in enumerate(positions):
            tags[pos] = i//2
        try:
            for _ in range(rng.choice(DELAYS)):
                board.play(menu(board, rng, 1)[0])
                tags.append(8)
            pair = tuple(menu(board, rng, 2))
        except RuntimeError:
            continue
        if len(board.legal_moves(include_pass=False)) >= 7:
            return board, tags, pair


def complete(board, black: int, seed: int) -> tuple:
    play = board.copy()
    play.play(black)
    white = menu(play, random.Random(seed), 1)[0]
    play.play(white)
    play.play(100)
    play.play(100)
    if not play.game_over or len(play.move_history) != len(board.move_history)+4:
        raise AssertionError('Unfinished game')
    return white, play.score()['margin_black'] > 0.


def intervention(t: Task, rng: random.Random) -> tuple:
    """Each toggle swaps a marked stone with an unmarked stone of the same colour."""
    for _ in range(100):
        board, tags, _ = opening(rng)
        base = board.move_history
        addresses = [[j for j, k in enumerate(tags) if k == i//2][i % 2] for i in t.inputs()]
        swaps = []
        for j in addresses:
            partners = [k for k in range(j % 2, 32, 2) if tags[k] == 8 and k not in swaps]
            swaps.append(rng.choice(partners))
        legal = board.legal_moves(include_pass=False)
        for _ in range(80):
            pair = tuple(rng.sample(legal, 2))
            h = base.copy()
            ok = True
            for color in (0, 1):
                used = [(j, k) for j, k in zip(addresses, swaps) if j % 2 == color]
                pool = base[color:32:2]
                low = [x for x in pool if closest([x], pair, 0) == 0]
                high = [x for x in pool if x not in low]
                if min(len(low), len(high)) < len(used):
                    ok = False
                    break
                rng.shuffle(low)
                rng.shuffle(high)
                for j, k in used:
                    h[j], h[k] = low.pop(), high.pop()
                rest = low+high
                for i in range(color, 32, 2):
                    if i not in addresses and i not in swaps:
                        h[i] = rest.pop()
            if ok:
                break
        if not ok:
            continue
        rows = []
        for bits in range(1 << len(addresses)):
            order = h.copy()
            for i, (j, k) in enumerate(zip(addresses, swaps)):
                if (bits >> i) & 1:
                    order[j], order[k] = order[k], order[j]
            check = replay(order)
            if (check.position_key() != board.position_key() or
                    check.legal_moves(include_pass=False) != legal or order[32:] != base[32:]):
                raise AssertionError('Leaked position, suffix or legality')
            y = t.teacher(order, tags, pair)
            rows.append((order, y))
        labels = [r[1] for r in rows]
        if sum(labels)*2 != len(labels):
            raise AssertionError('Unbalanced routing')
        for j in range(len(addresses)):
            if all(labels[i] == labels[i ^ (1 << j)] for i in range(len(rows))):
                raise AssertionError('One of the requested events is redundant')
        return tags, pair, rows
    raise ArithmeticError('No legal intervention found')


def exam(mode: str, mask: int, code: int | None, panel: list, *, factory=Bank) -> tuple:
    if code is None or int(REQUIRES[code]) & ~mask:
        return .5, 0.
    bank = factory(mode)
    groups, total = 0, 0
    for tags, pair, rows in panel:
        hits = 0
        for moves, y in rows:
            bank.begin(mask)
            for point, tag in zip(moves, tags):
                bank.push(point, tag)
            bits = np.zeros(16, np.uint8)
            for marker, (a, b) in bank.read().items():
                bits[2*marker], bits[2*marker+1] = signed(a, pair), signed(b, pair)
            hits += int(action(code, bits) == y)
        groups += int(hits == len(rows))
        total += hits
    return total/(len(panel)*len(panel[0][2])), groups/len(panel)


def resident(p: Student) -> int:
    """Bytes reachable at decision time, excluding counters and module tables."""
    seen = set()
    def size(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        n = sys.getsizeof(x)
        if isinstance(x, Bank):
            return n+size(x.kind)+size(x.capacity)+size(x.data)
        if isinstance(x, dict):
            return n+sum(size(k)+size(v) for k, v in x.items())
        if isinstance(x, (list, tuple)):
            return n+sum(map(size, x))
        if hasattr(x, '__dict__'):
            return n+size(vars(x))
        return n
    return size({k: v for k, v in vars(p).items() if k != 'cost'})


def summarize(p: Student, q: Counter, ledger: list) -> dict:
    c = p.cost
    n = c['games']
    s = dict(games=n, paid=c['paid'], online=q['hit']/n, black=q['win']/n, cold=c['cold'],
             peak=c['peak'], state=c['state']/n, resident=c['resident']/n, shadow=c['shadow']/n,
             displaced=c['displaced']/n, solver=c['solver']/n, votes=c['ballots']/n,
             ballot_bytes=c['ballot_bytes']/n, object_peak=q['peak'], object_end=resident(p),
             loss=q['loss'], first_return=q['first']/14, mix=q['mix']/60, moves=q['moves']/n,
             predict_us=q['predict']*1.e6/n, settle_us=q['settle']*1.e6/n,
             micros=(q['predict']+q['settle'])*1.e6/n)
    for key in ('expand', 'activations', 'dropped', 'wakes', 'reuse', 'readout', 'freeze'):
        s[key] = c[key]
    for name, count in SIZES.items():
        records = [t for t in ledger if t['group'] == name]
        if len(records) != count:
            raise AssertionError('Incomplete teaching')
        s[name+'_online'] = q[name]/(LIMIT*count)
        s[name+'_paid'] = sum(r['paid'] for r in records)/count
        s[name+'_freeze'] = sum(r['operation'] == 'freeze' for r in records)/count
        if name == 'N':
            continue
        for k in ('joint', 'single', 'n80', 'exact'):
            s[name+'_'+k] = sum(r[k] for r in records)/count
        s[name+'_miss'] = sum(r['n80'] > LIMIT for r in records)
        for cap in (16, 32, 48, 64):
            s[f'{name}_at{cap}'] = sum(r['n80'] <= cap for r in records)/count
    return s


def run(seed: int, *, modes: tuple = MODES, factory=Student, bank_factory=Bank) -> tuple:
    tasks = course(seed)
    rng = random.Random(seed*41305)
    panels = {t.key: [intervention(t, rng) for _ in range(4)] for t in tasks if t.code is not None}
    pupils = {m: factory(m) for m in modes}
    ledgers = {m: [] for m in pupils}
    seals = {m: {} for m in pupils}
    stats = {m: Counter() for m in pupils}
    traces = {m: sha256() for m in pupils}
    tape = sha256()
    boards, noise = random.Random(seed*75071), random.Random(seed*13027)
    for phase, seq in schedule(tasks, seed):
        for i, task in enumerate(seq):
            base, tags, pair = opening(boards)
            moves = base.move_history
            y = task.teacher(moves, tags, pair) if task.code is not None else noise.randrange(2)
            flip = noise.random() < .06
            reply = boards.getrandbits(64)
            tape.update(bytes([len(moves), *moves, *tags, *pair, y, int(flip)]))
            offers = {}
            for m, p in pupils.items():
                q = stats[m]
                start = perf_counter()
                p.start()
                for point, marker in zip(moves, tags):
                    p.observe(point, marker)
                offers[m] = p.act(task.key, pair)
                q['predict'] += perf_counter()-start
                if i <= 2 or (i % 8 == 0 and p.trial is not None):
                    q['peak'] = max(q['peak'], resident(p))
                mask = p.bank.data[0] if p.bank.kind != 'fifo' else 0
                for code, ref in seals[m].values():
                    if int(REQUIRES[code]) & ~mask:
                        q['loss'] = max(q['loss'], ref)
            for m, p in pupils.items():
                q, d = stats[m], offers[m]
                good = d.choice == y
                white, win = complete(base, pair[d.choice], reply)
                start = perf_counter()
                report = p.settle(bool(good ^ flip) if d.buy else None)
                q['settle'] += perf_counter()-start
                traces[m].update(bytes([d.choice, white, int(d.buy), int(good), int(d.cold)]))
                q['hit'] += int(good)
                q['moves'] += len(moves)
                q['win'] += int(win)
                if phase == 'new':
                    q[task.group] += int(good)
                if phase == 'return' and i == 0:
                    q['first'] += int(good)
                if phase == 'mix':
                    q['mix'] += int(good)
                if report:
                    if report.key != task.key or phase != 'new':
                        raise AssertionError('Unexpected registration')
                    entry = dict(asdict(report), group=task.group, target=task.code,
                                 mask=p.kept(), game=p.cost['games'])
                    if task.code is not None:
                        single, joint = exam(m, p.kept(), report.code, panels[task.key], factory=bank_factory)
                        entry.update(single=single, joint=joint, n80=report.paid if joint >= .8 else LIMIT+1,
                                     exact=int(report.code == task.code))
                        if report.code is not None:
                            seals[m][task.key] = report.code, joint
                    ledgers[m].append(entry)
    records = {}
    for m, p in pupils.items():
        if p.cost['games'] != 1176 or len(ledgers[m]) != len(tasks):
            raise AssertionError('Incomplete stream')
        records[m] = dict(ledger=ledgers[m], summary=summarize(p, stats[m], ledgers[m]),
                          trace=traces[m].hexdigest())
    for equivalent in ('slots4', 'shear4'):
        if equivalent not in records:
            continue
        if any(records[equivalent][k] != records['ring4'][k] for k in ('trace', 'ledger')):
            raise AssertionError('Equivalent encodings disagree')
    return seed, dict(methods=records, stream=tape.hexdigest())


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, result in pool.map(run, SEEDS):
            rows[seed] = result
            print(seed, result['methods']['ring4']['summary']['X_joint'], flush=True)
    data = {m: [r['methods'][m]['summary'] for r in rows.values()] for m in MODES}
    means = {m: {k: np.mean([x[k] for x in group]) for k in group[0]} for m, group in data.items()}
    def diff(m):
        return {k: paired([u[k]-v[k] for u, v in zip(data['ring4'], data[m])]) for k in means[m]}
    result = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), means=means,
                  ring_minus={m: diff(m) for m in MODES if m != 'ring4'}, rows=rows)
    OUT.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

