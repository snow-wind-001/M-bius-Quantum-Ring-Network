"""Audit every paid action, then measure never-trained exams and paired cohort effects."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from experiments import tidal_engine as sim
from experiments.dune_engine import AT, DATA, TEXT, TEXTFILE, answer, digest, require
from experiments.dune_engine_score import board_sets
from experiments.reef_engine_dev import FILES, save
from experiments.reef_engine_score import finalize, stats
from experiments.tidal_engine_dev import LAST, old
from mqr.studies.buoyant_engine import features, rule
from mqr.studies.tidal_engine import Delay, GoBoard, public
from mqr.studies.tidal_engine_online import ARMS, DIM, Student, margins

OUT = DATA / 'tidal_engine.json'
B = 5000
ROWS = ['shared', 'bit', 'board', 'shape', 'fixed']


def observe(prefix: list, pair: list, nets: dict) -> tuple:
    """Only the public view and trained frozen arrays enter candidate features."""
    b, d = GoBoard(10), Delay(8)
    for p in prefix:
        b.play(p)
        if p < 100:
            d.push(p)
    require(d.rows == [p + 1 for p in reversed([p for p in prefix if p < 100][-8:])], 'history')
    z = public(b, d, pair)
    values = [margins(z, pair, nets[k], k == 'board') for k in ('point', 'bit', 'board')]
    base = np.zeros((2, DIM))
    base[:, 0] = rule(features(b, d, pair))
    return np.stack([*values, margins(z, pair, []), base]), z[2].fallback, tuple(b.board)


def row_id(mode: str) -> int:
    return ROWS.index(mode) if mode in ROWS else 0


class Exam:
    """Read only AFTER the acquisition. No assessment returned by enroll()."""

    def __init__(self, cases: dict, nets: dict, keys: dict):
        cases = [cases[str(j)] for j in range(len(cases))]
        self.codes = np.array([[keys[t]['code'] for t in row] for row in TEXT])
        require((self.codes == np.arange(4)[:, None]).all(), 'test language')
        self.y = np.array([[answer(k, r['pair'], r['verdict']) for r in cases] for k in (0, 2)])
        self.strict = self.y >= 0
        rows = [observe(r['history'], r['pair'], nets) for r in cases]
        self.x = np.stack([x[0] for x in rows]).transpose(1, 2, 0, 3).copy()
        self.fallback = np.array([x[1] for x in rows])
        self.boards = {x[2] for x in rows}

    def enroll(self, student: Student, code: int) -> tuple:
        f = code // 2
        require((self.codes[code, 2:] == code).all(), 'held out phrases')
        return row_id(student.kind), f, student.weights(f).copy()

    def values(self, channel: tuple) -> np.ndarray:
        i, f, w = channel
        z = self.x[i, f] @ w
        picks = np.where(z == 0., self.fallback, z) > 0
        return np.where(self.strict[f], picks == self.y[f], .5)


def run(stream: dict, mode: str, cases: dict, exam: Exam) -> dict:
    source = stream['source']
    student = Student(mode, source)
    arm = 'split' if mode == 'split' else 'shared'
    events = [e for g in stream['games']['common'] + stream['games'][arm] for e in g['events']]
    old_op = stream['stream'][0][0]
    actual = mode in ('shared', 'split')
    charges, actions, steps, curves, retained = [], [], [], [], []
    for j, (event, (x, fallback, _)) in enumerate(zip(events, cases['common'] + cases[arm], strict=True)):
        op, variant = stream['stream'][j]
        code = int(exam.codes[op, variant])
        require(code == event['code'], 'language routing')
        if j == 48:
            student.switch()
            retained.append(exam.enroll(student, old_op))
        if j < 96 and j % 24 == 0:
            curves.append([exam.enroll(student, op)])
        pick, buy, score = student.offer(x[row_id(mode), code // 2], code, fallback,
                                         j >= 96, None if actual else event['buy'])
        if actual:
            require((pick, buy, score) == (event['move'], event['buy'], event['score']), 'decision')
        y = answer(op, event['pair'], event['verdict'])
        hit = 0 if y == -1 else (1 if pick == y else -1)
        require(not buy or event['buy'], 'additional feedback')
        from_receipt = event['ok'] * (1 if pick == event['move'] else -1)
        require(hit == from_receipt, 'counterfactual correctness')
        step = student.settle(from_receipt if buy else None)
        if actual:
            require(step == event['step'], 'update mismatch')
        charges.append(int(buy))
        actions.append(hit)
        if buy:
            steps.append(step)
            curves[-1].append(exam.enroll(student, op))
            if j >= 48:
                retained.append(exam.enroll(student, old_op))
    require(sum(charges) == student.buys, 'fee')
    if actual:
        summary = stream['summary'][arm]
        require(student.buys == summary['fees'] and summary['drift'] == student.drift and
                student.removed == summary['removed'] and summary['targets'] == student.targets.tolist(),
                'live snapshot')
    return dict(source=source, curves=curves, retained=retained, actions=actions, fees=charges,
                steps=steps, protected=student.targets.tolist(), drift=student.drift,
                peak=student.peak, final=student.size(), checks=student.checks,
                removed=student.removed, rejected=0, retractions=0)


def interval(point: float, values: np.ndarray) -> list:
    return [float(point), *np.quantile(values, [.025, .975]).tolist()]


def combined(items: list) -> dict:
    return dict(both=interval(np.mean([i[0] for i in items]), np.mean([i[1] for i in items], 0)),
                distance_new=interval(*items[0]), probability_new=interval(*items[1]))


class Bootstrap:
    """Pair by student and test board, stratify by old family."""

    def __init__(self, sources: np.ndarray, n: int, rng_seed: int, strata: int = 1):
        self.index = [np.flatnonzero(sources == k) for k in (0, 1)]
        require(all(len(i) == 8 for i in self.index), 'student balance')
        rng = np.random.default_rng(rng_seed)
        self.students = [rng.multinomial(8, np.full(8, 1 / 8), B) / 8. for _ in self.index]
        self.test = np.zeros((B, n))
        for i in range(strata):
            m = len(self.test[0, i::strata])
            self.test[:, i::strata] = rng.multinomial(m, np.full(m, 1 / m), B) / n

    def draw(self, values: np.ndarray, mask: np.ndarray, source: int) -> tuple:
        x = values[self.index[source]]
        users = self.students[source]
        if x.ndim == 1:
            return x.mean(), users @ x
        weight = self.test @ mask.astype(float)
        require(weight.min() > 0., 'missing strict questions')
        rep = ((self.test @ (x * mask).T) * users).sum(1) / weight
        return x[:, mask].mean(), rep

    def measure(self, values: np.ndarray, exam: Exam, key: str) -> dict:
        estimates = []
        for s in (0, 1):
            f = s if key.startswith('old') else 1 - s
            mask = np.ones_like(exam.strict[f]) if key == 'end_half' else exam.strict[f]
            estimates.append(self.draw(values, mask, s))
        return combined(estimates)


def delta(x: tuple, y: tuple) -> tuple:
    return x[0] - y[0], x[1] - y[1]


def distribution(rows: dict, probes: list, source: np.ndarray) -> dict:
    """Three estimands to diagnose different tie rates under a matched prefix."""
    bootstrap = Bootstrap(source, sim.EXTRA, 301812, 7)
    report = {}
    for mode in ('shared', 'matched', 'demo', 'shape', 'frozen'):
        values = [np.array([ex.values(s['curves'][2][-1]) for s in rows[mode]]) for ex in probes]
        data = {}
        for subset in ('strict', 'common', 'half'):
            res = [[], [], []]
            for s in (0, 1):
                mask = [x.strict[1-s] for x in probes]
                if subset == 'common':
                    mask = [mask[0] & mask[1]] * 2
                if subset == 'half':
                    mask = [np.ones_like(mask[0])] * 2
                for i in (0, 1):
                    res[i].append(bootstrap.draw(values[i], mask[i], s))
                res[2].append(delta(res[1][-1], res[0][-1]))
            data[subset] = {k:combined(vals) for k, vals in
                            zip(('random', 'heuristic', 'gap'), res, strict=True)}
        report[mode] = data
    return dict(method=report, strict=[p.strict.sum(1).tolist() for p in probes],
                common=(probes[0].strict & probes[1].strict).sum(1).tolist())


def main() -> None:
    start = perf_counter()
    data = json.loads(sim.OUT.read_text())
    require(data['inputs'] == sim.inputs(), 'input changed')
    for j in range(sim.EXTRA):
        a, b = (data[k][str(j)]['history'] for k in ('random', 'heuristic'))
        require(a[:8] == b[:8] and len(a) == len(b) == AT[1 + j % 7], 'paired depths')
    live, panels = board_sets(data)
    historical = {tuple(b.board) for b, *_ in old()}
    development = {tuple_board for path in (*FILES, LAST)
                   for tuple_board in board_sets(json.loads(path.read_text()))[1]}
    groups = {'old':historical, 'development':development, 'live':live, 'exam':panels}
    keys, nets = json.loads(TEXTFILE.read_text())['keys'], sim.nets()
    exam = Exam(data['panels'], nets, keys)
    require(exam.boards == panels and len(panels) == sim.N, 'panel count')
    probes = [Exam(data[k], nets, keys) for k in ('random', 'heuristic')]
    groups.update(random=probes[0].boards, heuristic=probes[1].boards)
    overlap = {a + '_' + b:len(groups[a] & groups[b]) for a in groups for b in groups if a < b}
    require(not any(overlap.values()), 'overlap: ' + str(overlap))
    print('disjoint boards', {k:len(z) for k, z in groups.items()}, perf_counter() - start, flush=True)
    streams = [data['streams'][str(seed)] for seed in sim.SEEDS]
    source = np.array([r['source'] for r in streams])
    rows = {a:[] for a in ARMS}
    for stream in streams:
        cases = {k:[observe(g['history'][:t], e['pair'], nets) for g in games
                    for t, e in zip(AT, g['events'], strict=True)] for k, games in stream['games'].items()}
        for mode in ARMS:
            rows[mode].append(run(stream, mode, cases, exam))
    print('replayed', perf_counter() - start, flush=True)
    check = distribution(rows, probes, source)
    values = {a:[finalize(r, exam) for r in group] for a, group in rows.items()}
    report, contrasts = {a:{} for a in ARMS}, {a:{} for a in ARMS[1:]}
    sampling = Bootstrap(source, sim.N, 305000)
    for mode in ARMS:
        for key in values[mode][0]:
            z = np.array([r[key] for r in values[mode]])
            for k in ([key, 'end_half'] if key == 'end' else [key]):
                report[mode][k] = sampling.measure(z, exam, k)
                if mode != 'shared':
                    ref = np.array([r[key] for r in values['shared']])
                    contrasts[mode][k] = sampling.measure(ref - z, exam, k)
        print(mode, {k:round(x['both'][0], 5) for k,x in report[mode].items()}, flush=True)
    gates = {mode:bool(contrasts[mode]['end']['both'][1] > 0)
             for mode in ('split', 'matched', 'fixed', 'frozen')}
    gates['level'] = bool(report['shared']['end']['both'][0] >= .8)
    games = {}
    for k in ('common', 'shared', 'split'):
        matches = [g for r in streams for g in r['games'][k]]
        games[k] = dict(n=len(matches), black=sum(g['score'] > 0 for g in matches),
                        margin=float(np.mean([g['score'] for g in matches])),
                        length=float(np.mean([len(g['history']) for g in matches])))
    result = dict(inputs=data['inputs'], archive=digest(sim.OUT), estimates=report, diff=contrasts,
                  stats={a:stats(group) for a, group in rows.items()}, gates=gates, trials=rows,
                  strict=exam.strict.sum(1).tolist(), games=games, seconds=data['elapsed'],
                  gtp=sum(t['n'] for t in games.values()) * 8 + sim.N + 2 * sim.EXTRA,
                  demonstrations=1024, overlap=overlap, counts={k:len(g) for k,g in groups.items()},
                  probes=check, prior_bytes=sum(t.nbytes for w in nets['point'] for t in w))
    save(OUT, result)
    print(games, gates, 'seconds', perf_counter() - start)


if __name__ == '__main__':
    main()
