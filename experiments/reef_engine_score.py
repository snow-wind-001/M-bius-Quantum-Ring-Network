"""Independently score new families, counterfactual shadows and old protected controls."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from experiments import reef_engine as sim, reef_engine_reset as reset
from experiments.dune_engine import AT, DATA, TEXT, TEXTFILE, answer, digest
from experiments.dune_engine_score import board_sets
from experiments.reef_engine_dev import FILES, save, training
from mqr.studies.buoyant_engine import features, rule
from mqr.studies.reef_engine import Delay, GoBoard, pack, require, view
from mqr.studies.reef_engine_online import ARMS, TEMP, Online, seed_state

OUT = DATA / 'reef_engine.json'
B = 5000


def observe(history: list, pair: list) -> tuple:
    b, d = GoBoard(10), Delay(8)
    for p in history:
        b.play(p)
        if p < 100:
            d.push(p)
    require(d.rows == [p + 1 for p in reversed([p for p in history if p < 100][-8:])], 'FIFO')
    return view(b, d, pair), view(b, d, pair, False), rule(features(b, d, pair))


def observations(games: list) -> list:
    return [observe(g['history'][:t], e['pair']) for g in games
            for t, e in zip(AT, g['events'], strict=True)]


class Exam:
    """Cache immutable profiles, never expose panel features or scores to online updates."""

    def __init__(self, rows: dict, keys: dict):
        panel = [rows[str(i)] for i in range(sim.N)]
        self.codes = np.asarray([[keys[t]['code'] for t in row] for row in TEXT])
        require((self.codes == np.arange(4)[:, None]).all(), 'unexpected language drift')
        self.y = np.array([[answer(q, r['pair'], r['verdict']) for r in panel] for q in (0, 2)])
        self.strict = self.y >= 0
        self.top_ties = sum(r['verdict']['top_count'] > 1 for r in panel)
        self.both_zero = sum(r['verdict']['probabilities'] == [0., 0.] for r in panel)
        cases = [observe(t['history'], t['pair']) for t in panel]
        self.matrices = [pack([o[k] for o in cases]) for k in (0, 1)]
        self.geo = np.array([o[2] for o in cases])
        self.known = defaultdict(dict)
        self.predicted = {}
        self.route_checks = 0

    def enroll(self, s: Online, op: int) -> tuple:
        # The two untrained rewrites have the exact same Qwen route; grade them together.
        a, b = self.codes[op, 2:]
        require(op == a == b, 'both test phrases must route identically')
        self.route_checks += 2
        f = op // 2
        k = (-1 if s.kind == 'fixed' else int(s.kind == 'no_history'), f)
        w = s.weights(f)
        token = w.tobytes()
        if token not in self.known[k]:
            self.known[k][token] = (len(self.known[k]), w.copy())
        return k, self.known[k][token][0]

    def evaluate(self) -> None:
        """Vectorized equivalent to comparing log masses on each side of the bisector."""
        for key, entries in self.known.items():
            i, f = key
            x, delta, sign, fallback = self.matrices[max(0, i)]
            w = np.asarray([w for _, w in entries.values()])
            out = np.empty((len(w), sim.N))
            for start in range(0, len(w), 48):
                sl = slice(start, start + 48)
                if i == -1:
                    v = self.geo[:, None]
                elif f == 0:
                    v = delta @ w[sl].T
                else:
                    z = (x.reshape(sim.N * 100, -1) @ w[sl].T).reshape(sim.N, 100, -1)
                    z /= TEMP[1]
                    z -= z.max(1, keepdims=True)
                    v = (np.exp(z) * sign[:, :, None]).sum(1)
                pick = np.where(v == 0., fallback[:, None], v) > 0.
                out[sl] = np.where(self.y[f] < 0, .5, pick.T == self.y[f])
            self.predicted[key] = out

    def values(self, token: tuple) -> np.ndarray:
        return self.predicted[token[0]][token[1]]


def run(stream: dict, mode: str, case: dict, exam: Exam, state: tuple) -> dict:
    """Only purchased lead judgments can train shadows. Ties stay charged."""
    source = stream['source']
    student = Online(mode, state, source)
    arm = 'split' if mode == 'split' else 'shared'
    main = mode in ('shared', 'split')
    events = [e for g in stream['games']['common'] + stream['games'][arm] for e in g['events']]
    obs = case['common'] + case[arm]
    old_op = stream['stream'][0][0]
    charges, actions, steps, curves, retained = [], [], [], [], []
    for j, (event, x) in enumerate(zip(events, obs, strict=True)):
        op, variant = stream['stream'][j]
        code = int(exam.codes[op, variant])
        require(event['code'] == code and j < 104, 'stream alignment')
        if j == 48:
            student.switch()
            retained.append(exam.enroll(student, old_op))
        if j < 96 and j % 24 == 0:
            curves.append([exam.enroll(student, op)])
        move, buy, v = student.offer(x[int(mode == 'no_history')], code, j >= 96,
                                     None if main else event['buy'], x[2])
        if main:
            require((move, buy, v) == (event['move'], event['buy'], event['score']), 'live bid')
        y = answer(op, event['pair'], event['verdict'])
        hit = 0 if y == -1 else (1 if y == move else -1)
        require(not buy or event['buy'], 'shadow asked for extra feedback')
        from_receipt = event['ok'] * (1 if move == event['move'] else -1)
        require(hit == from_receipt, 'shadow grade')
        step = student.settle(from_receipt if buy else None)
        if main:
            require(step == event['step'], 'live update')
        charges.append(int(buy))
        actions.append(hit)
        if buy:
            steps.append(step)
            curves[-1].append(exam.enroll(student, op))
            if j >= 48:
                retained.append(exam.enroll(student, old_op))
    require(student.buys == sum(charges), 'charge')
    if main:
        summary = stream['summary'][arm]
        require(student.buys == summary['fees'] and student.drift == summary['drift'], 'ledger')
    return dict(source=source, curves=curves, retained=retained, actions=actions, fees=charges,
                steps=steps, protected=student.targets.tolist(), drift=student.drift,
                peak=student.peak, final=student.size(), checks=student.checks,
                rejected=student.rejected, retractions=student.retractions)


def finalize(row: dict, exam: Exam) -> dict:
    s = row['source']
    out = {}
    courses = []
    for j, path in enumerate(row.pop('curves')):
        f = s if j < 2 else 1 - s
        x = np.array([exam.values(t) for t in path])
        curve = x[:, exam.strict[f]].mean(1)
        reached = curve >= .8
        first = next((i for i, v in enumerate(reached) if v), 25)
        sustained = next((i for i in range(len(reached)) if reached[i:].all()), 25)
        courses.append(dict(family=f, curve=curve.tolist(), n80=first, stable=sustained,
                            paid=len(path) - 1))
        if j == 2:
            out.update(pre=x[0], end=x[-1])
        if j == 3:
            out.update(final_new=x[-1])
    row['courses'] = courses
    old = np.array([exam.values(t) for t in row.pop('retained')])
    rates = old[:, exam.strict[s]].mean(1)
    row['old'] = rates.tolist()
    target = np.array(row['actions'][48:96])
    review = np.array(row['actions'][96:])
    out.update(old_before=old[0], old_end=old[-1], old_change=old[-1] - old[0],
               worst=float(rates[0] - rates.min()), total=sum(row['fees']),
               early_fee=sum(row['fees'][:48]), late_fee=sum(row['fees'][48:]),
               live=float((target[target != 0] > 0).mean()),
               live_half=float(.5 + .5 * target.mean()), review_half=float(.5 + .5 * review.mean()))
    return out


def stats(rows: list) -> dict:
    def count(x: np.ndarray):
        return dict(n=x.size, correct=int((x > 0).sum()), ties=int((x == 0).sum()))

    phases = []
    for j in range(4):
        courses = [r['courses'][j] for r in rows]
        phases.append(dict(
            paid=sum(c['paid'] for c in courses),
            reached=sum(c['n80'] <= 24 for c in courses),
            stable=sum(c['stable'] <= 24 for c in courses),
            zero=sum(c['n80'] == 0 for c in courses),
            capped=float(np.mean([c['n80'] for c in courses])),
            stable_capped=float(np.mean([c['stable'] for c in courses])),
            completed=sum(c['curve'][-1] >= .8 for c in courses),
        ))
    acts = np.array([r['actions'] for r in rows])
    buys = np.array([r['fees'] for r in rows], bool)
    steps = np.array([step for r in rows for step in r['steps']])
    new_steps = np.array([v for r in rows for v in r['steps'][sum(r['fees'][:48]):]])
    return dict(phases=phases, live=count(acts[:, 48:96]), review=count(acts[:, 96:]),
                purchased=count(acts[buys]), new_purchased=count(acts[:, 48:][buys[:, 48:]]),
                steps=steps.size, updated=int((steps > 1.e-12).sum()),
                new_updated=int((new_steps > 1.e-12).sum()),
                new_mean_step=float(new_steps.mean()) if new_steps.size else None,
                max_drift=max(r['drift'] for r in rows),
                n_anchors=sum(len(r['protected']) for r in rows),
                rejects=sum(r['rejected'] for r in rows), retract=sum(r['retractions'] for r in rows),
                checks=sum(r['checks'] for r in rows),
                peak=max(r['peak'] for r in rows),
                final=float(np.mean([r['final'] for r in rows])))


class Bootstrap:
    def __init__(self, source: np.ndarray, exam: Exam):
        self.index = [np.flatnonzero(source == f) for f in (0, 1)]
        require(all(len(ix) == 8 for ix in self.index), 'balance')
        rng = np.random.default_rng(295621)

        def weights(n):
            return rng.multinomial(n, np.full(n, 1 / n), B) / n
        self.people = [weights(8), weights(8)]
        self.test = weights(sim.N)
        self.board = []
        for mask in exam.strict:
            z = self.test * mask
            self.board.append(z / z.sum(1, keepdims=True))
        self.strict = exam.strict

    def measure(self, z: np.ndarray, key: str, half: bool = False) -> dict:
        def interval(point: float, rep: np.ndarray):
            return [float(point), *np.quantile(rep, [.025, .975]).tolist()]
        units, replicate = [], []
        for s, index in enumerate(self.index):
            value = z[index]
            re = self.people[s] @ value
            family = s if key.startswith('old') else 1 - s
            if z.ndim == 2:
                w = self.test if half else self.board[family]
                re = (re * w).sum(1)
                if not half:
                    value = value[:, self.strict[family]]
            units.append(value.mean())
            replicate.append(re)
        return dict(both=interval(np.mean(units), np.mean(replicate, 0)),
                    probability_new=interval(units[1], replicate[1]),
                    distance_new=interval(units[0], replicate[0]))


def main() -> None:
    data = json.loads(sim.OUT.read_text())
    require(data['inputs'] == sim.locked(), 'inputs')
    corrected = json.loads(reset.OUT.read_text())
    require(corrected['archive'] == digest(sim.OUT) and
            corrected['plan'] == reset.LOCK == digest(reset.PLAN), 'reset source')
    first_live, first_tests = board_sets(data)
    discarded = {}
    for k, student in data['streams'].items():
        wrong = student['games']['split']
        discarded[k] = dict(paid=sum(e['buy'] for g in wrong for e in g['events']),
                            targets=student['summary']['split']['targets'],
                            games=len(wrong), black=sum(g['score'] > 0 for g in wrong))
        student['games']['split'] = corrected['streams'][k]['games']
        student['summary']['split'] = corrected['streams'][k]['summary']
    sets, fees = training()
    blank, more = training(False)
    require(more == fees == data['fees'], 'old bill')
    warm = [seed_state(r, f) for f, r in enumerate(sets)]
    muted = [seed_state(r, f) for f, r in enumerate(blank)]
    exam = Exam(data['panels'], json.loads(TEXTFILE.read_text())['keys'])
    rows = {a: [] for a in ARMS}
    streams = [data['streams'][str(seed)] for seed in sim.SEEDS]
    for stream in streams:
        case = {k: observations(games) for k, games in stream['games'].items()}
        f = stream['source']
        for arm in ARMS:
            rows[arm].append(run(stream, arm, case, exam,
                                 muted[f] if arm == 'no_history' else warm[f]))
    print('profile count', {k: len(v) for k, v in exam.known.items()}, flush=True)
    exam.evaluate()
    values = {a: [finalize(r, exam) for r in group] for a, group in rows.items()}
    report, contrasts = {a: {} for a in ARMS}, {a: {} for a in ARMS[1:]}
    engine = Bootstrap(np.array([s['source'] for s in streams]), exam)
    for key in values['shared'][0]:
        for a in ARMS:
            v = np.array([t[key] for t in values[a]])
            if a == 'shared':
                base = v
            for half in ((False, True) if key == 'end' else (False,)):
                k = key + ('_half' if half else '')
                report[a][k] = engine.measure(v, key, half)
                if a != 'shared':
                    contrasts[a][k] = engine.measure(base - v, key, half)
    gates = {a: bool(contrasts[a]['end']['both'][1] > 0) for a in ('split','matched','fixed')}
    gates['level'] = bool(report['shared']['end']['both'][0] >= .80)
    live, tests = board_sets(data)
    overlap = {}
    for path in FILES:
        g, b = board_sets(json.loads(path.read_text()))
        overlap[path.name] = len((g | b) & (live | tests))
    games = {}
    for k in ('common', 'shared', 'split'):
        matches = [g for r in streams for g in r['games'][k]]
        games[k] = dict(n=len(matches), black=sum(t['score'] > 0 for t in matches),
                        margin=float(np.mean([t['score'] for t in matches])),
                        length=float(np.mean([len(t['history']) for t in matches])))
    result = dict(inputs=data['inputs'], archive=digest(sim.OUT), estimates=report, diff=contrasts,
                  stats={a: stats(items) for a, items in rows.items()}, gates=gates,
                  trials=rows, unique_live=len(live), unique_tests=len(tests),
                  overlap=len(live & tests), earlier_overlap=overlap,
                  strict=exam.strict.sum(1).tolist(), equal_top=exam.top_ties,
                  both_zero=exam.both_zero, games=games, source_fees=fees,
                  seconds=data['elapsed'], reset_seconds=corrected['elapsed'],
                  correction=digest(reset.OUT), discarded=discarded, all_gtp=4224,
                  first_overlap=len(first_live & first_tests),
                  GTP=sum(q['n'] for q in games.values()) * 8 + sim.N)
    save(OUT, result)
    print(games, gates)
    for a in ARMS:
        print(a, {k:round(v['both'][0], 5) for k, v in report[a].items()})


if __name__ == '__main__':
    main()

