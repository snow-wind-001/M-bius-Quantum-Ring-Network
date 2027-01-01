"""Paired live prequential and unseen-board evaluation for both E28 cohorts."""

from __future__ import annotations

import json

import numpy as np

from experiments import dune_engine as first, dune_engine_pretrain as second
from experiments.dune_engine import ARMS, AT, DATA, SHADOW, TEXT, TEXTFILE, Student, answer, digest
from mqr.studies.dune_engine import GoBoard, require, signs
from mqr.studies.dune_engine_pretrain import KINDS, Learner, receipts


class Exam:
    def __init__(self, rows: dict, keys: dict):
        panel = list(rows.values())
        self.codes = np.array([[keys[t]['code'] for t in row] for row in TEXT])
        self.x = np.stack([signs(np.array(r['x'])) for r in panel])
        self.truth = np.array(
            [[answer(q, r['pair'], r['verdict']) for r in panel] for q in range(4)]
        )
        self.strict = self.truth[::2] >= 0
        self.top_ties = sum(r['verdict']['top_count'] > 1 for r in panel)
        self.double_zero = sum(r['verdict']['probabilities'] == [0.0, 0.0] for r in panel)

    def score(self, s, op: int, ideal: bool = False) -> np.ndarray:
        y = self.truth[op]

        def test(code):
            a = (self.x @ s.weights(code)) * (1 - 2 * (code % 2)) > 0
            return np.where(y < 0, 0.5, a == y)

        return test(op) if ideal else np.mean([test(c) for c in self.codes[op, 2:]], 0)

    def strict_components(self, values: np.ndarray) -> np.ndarray:
        return (values * self.strict).sum(-1) / self.strict.sum(-1)


def crossing(curve: list) -> tuple:
    ok = np.array(curve) >= 0.8
    return next((i for i in range(len(ok)) if ok[i]), 25), next(
        (i for i in range(len(ok)) if ok[i:].all()), 25
    )


def run(row: dict, arm: str, exam: Exam, examples: list | None) -> dict:
    if examples is None:
        s = Student(arm)
        driver, k = (arm, 0) if arm in ARMS else ('shared', SHADOW.index(arm) + 1)
    else:
        s = Learner(arm, examples)
        driver, k = 'warm', KINDS.index(arm)
    events = [e for g in row['games'][driver] for e in g['events']]
    require(len(events) == 104, 'trajectory length')
    op_order = [row['stream'][j][0] for j in range(0, 96, 24)]
    require(len(set(op_order)) == 4 and op_order[0] // 2 != op_order[1] // 2, 'lessons')
    first_op = sorted(op_order[:2], key=lambda q: q // 2)

    def old():
        return np.stack([exam.score(s, q) for q in first_op])

    before, after, ideal = [np.zeros((2, 2, len(exam.x))) for _ in range(3)]
    trend, records, steps = [], [], []
    scores, fees = [], []
    for j, e in enumerate(events):
        op, word = row['stream'][j]
        t, f = j // 48, op // 2
        require(e['code'] == exam.codes[op, word], 'route')
        if j == 48:
            trend.append(old())
        if j < 96 and j % 24 == 0:
            i = len(steps)
            paid_before = s.fee()
            before[t, f] = exam.score(s, op)
            curve = [float(before[t, f][exam.strict[f]].mean())]
        matched = e['proposals'][0][1] if s.arm == 'matched' else None
        decision = s.offer(np.array(e['x']), e['code'], j >= 96, matched)
        require(list(decision) == e['proposals'][k], 'different bid')
        y = answer(op, e['pair'], e['verdict'])
        z = 0 if y < 0 else (1 if decision[0] == y else -1)
        require(z == e['correct'][k], 'incorrect grade')
        buy = decision[1]
        step = s.settle(z if buy else None)
        require(abs(step - e['steps'][k]) < 1.0e-12, 'update')
        scores.append(z)
        fees.append(int(buy))
        if buy:
            require(j < 96, 'paid review')
            steps.append(step)
            curve.append(float(exam.score(s, op)[exam.strict[f]].mean()))
            if j >= 48:
                trend.append(old())
        if j < 96 and j % 24 == 23:
            after[t, f] = exam.score(s, op)
            ideal[t, f] = exam.score(s, op, True)
            n, stable = crossing(curve)
            records.append(
                dict(op=op, paid=s.fee() - paid_before, curve=curve, n80=n, stable=stable)
            )
            require(len(steps) - i == len(curve) - 1, 'feedback')
    require(row['fees'][arm] == sum(fees) == s.fee(), 'fees')
    drift = exam.strict_components(np.array(trend))
    hits = np.array(scores)
    cost = np.array(fees)
    learned = hits[cost.astype(bool)]
    late = hits[48:96]
    return dict(
        early=after[0],
        late=after[1],
        late_pre=before[1],
        late_ideal=ideal[1],
        old_before=trend[0],
        old_end=trend[-1],
        old_change=trend[-1] - trend[0],
        worst=float((drift[0] - drift).max(0).mean()),
        total=s.fee(),
        early_fee=int(cost[:48].sum()),
        late_fee=int(cost[48:].sum()),
        live=float((late[late != 0] > 0).mean()),
        live_half=float(0.5 + 0.5 * late.mean()),
        revisit=float(0.5 + 0.5 * hits[-8:].mean()),
        actions=scores,
        fees=fees,
        paid_ties=int((learned == 0).sum()),
        steps=steps,
        records=records,
    )


class Pairing:
    def __init__(self, n: int, exam: Exam):
        self.exam = exam
        rng = np.random.default_rng(28055)

        def weights(n):
            return rng.multinomial(n, np.full(n, 1 / n), 5000) / n

        self.people = weights(n)
        self.board = weights(len(exam.x))
        self.board_masks = []
        for m in exam.strict:
            w = self.board * m[None]
            self.board_masks.append(w / w.sum(1)[:, None])

    def measure(self, x: np.ndarray, half=False) -> list:
        if x.ndim == 1:
            value = x.mean()
            replicates = self.people @ x
        else:
            value = x.mean() if half else self.exam.strict_components(x).mean()
            replicates = np.zeros(len(self.people))
            for q in (0, 1):
                w = self.board if half else self.board_masks[q]
                replicates += 0.5 * ((self.people @ x[:, q]) * w).sum(1)
        return [float(value), *np.quantile(replicates, [0.025, 0.975]).tolist()]


def statistics(rows: list, exam: Exam) -> dict:
    actions = np.stack([r['actions'] for r in rows])
    buys = np.stack([r['fees'] for r in rows]).astype(bool)
    steps = np.array([step for r in rows for step in r['steps']])

    def phase(a, b):
        courses = [c for r in rows for c in r['records'][a:b]]
        return dict(
            n=len(courses),
            reached=sum(c['n80'] < 25 for c in courses),
            sustained=sum(c['stable'] < 25 for c in courses),
            mean_capped=float(np.mean([c['n80'] for c in courses])),
            zero=sum(c['n80'] == 0 for c in courses),
            cost=sum(c['paid'] for c in courses),
        )

    def counts(raw):
        return dict(total=raw.size, ties=int((raw == 0).sum()), hits=int((raw == 1).sum()))

    late = np.stack([r['late'] for r in rows])
    return dict(
        early=phase(0, 2),
        late=phase(2, 4),
        stages=[phase(i, i + 1) for i in range(4)],
        late_by_family=exam.strict_components(late).mean(0).tolist(),
        late_half_by_family=late.mean((0, 2)).tolist(),
        steps=len(steps),
        nonzero_steps=int((steps > 1.0e-12).sum()),
        mean_step=float(steps.mean()) if len(steps) else None,
        live_all=counts(actions[:, :96]),
        live_late=counts(actions[:, 48:96]),
        revisit=counts(actions[:, 96:]),
        purchased=counts(actions[buys]),
        trajectories=[r['records'] for r in rows],
    )


def board_sets(raw: dict) -> tuple:
    live, exams = set(), set()
    for r in raw['panels'].values():
        b = GoBoard(10)
        for p in r['history']:
            b.play(p)
        exams.add(tuple(b.board))
    for session in raw['streams'].values():
        for matches in session['games'].values():
            for g in matches:
                b = GoBoard(10)
                h = g['history']
                require(h[-2:] == [100, 100], 'terminal')
                for i, p in enumerate(h[: AT[-1] + 1]):
                    if i in AT:
                        live.add(tuple(b.board))
                    b.play(p)
    return live, exams


def main(pretrain: bool = False) -> None:
    module = second if pretrain else first
    source = json.loads(module.OUT.read_text())
    text = json.loads(TEXTFILE.read_text())
    exam = Exam(source['panels'], text['keys'])
    require(len(exam.x) == 384, 'exam')
    examples = None
    prior_cost = 0
    live, tests = board_sets(source)
    previous_overlap = 0
    if pretrain:
        base = json.loads(first.OUT.read_text())
        examples, prior_cost = receipts(base['streams'])
        require(
            source['first'] == digest(first.OUT) and source['prior_paid'] == prior_cost, 'source'
        )
        a, b = board_sets(base)
        previous_overlap = len((a | b) & (live | tests))
    arms = KINDS if pretrain else ARMS + SHADOW
    rows = {
        a: [run(source['streams'][str(seed)], a, exam, examples) for seed in module.SEEDS]
        for a in arms
    }
    pairing = Pairing(len(module.SEEDS), exam)
    summary = {a: statistics(rows[a], exam) for a in arms}
    estimates = {a: {} for a in arms}
    contrasts = {a: {} for a in arms[1:]}
    for k in (
        'early',
        'late',
        'late_pre',
        'late_ideal',
        'old_change',
        'old_before',
        'old_end',
        'worst',
        'total',
        'early_fee',
        'late_fee',
        'live',
        'live_half',
        'revisit',
        'paid_ties',
    ):
        z = {arm: np.array([r[k] for r in entries]) for arm, entries in rows.items()}
        for arm in arms:
            estimates[arm][k] = pairing.measure(z[arm])
            if k == 'late':
                estimates[arm]['late_half'] = pairing.measure(z[arm], True)
            if arm != arms[0]:
                contrasts[arm][k] = pairing.measure(z[arms[0]] - z[arm])
                if k == 'late':
                    contrasts[arm]['late_half'] = pairing.measure(z[arms[0]] - z[arm], True)
    games = {}
    for a in ('warm',) if pretrain else ARMS:
        records = [g for r in source['streams'].values() for g in r['games'][a]]
        games[a] = dict(
            n=len(records),
            black=sum(r['score'] > 0 for r in records),
            mean_margin=float(np.mean([r['score'] for r in records])),
            mean_length=float(np.mean([len(r['history']) for r in records])),
        )
    result = dict(
        archive=digest(module.OUT),
        plan=source['plan'],
        language=source['language'],
        codes=exam.codes.tolist(),
        seeds=list(module.SEEDS),
        games=games,
        unique_live=len(live),
        unique_exam=len(tests),
        overlap=len(live & tests),
        first_overlap=previous_overlap,
        prior_cost=prior_cost,
        policy_ties=int((~exam.strict[0]).sum()),
        double_zero=exam.double_zero,
        distance_ties=int((~exam.strict[1]).sum()),
        top_ties=exam.top_ties,
        anchor_drift=max(r.get('drift', 0.0) for r in source['streams'].values()),
        seconds=source['seconds'],
        gtp=sum(g['n'] * len(AT) for g in games.values()) + len(tests),
        stats=summary,
        estimates=estimates,
        paired=contrasts,
        pass_difference=bool(contrasts['fixed']['late'][1] > 0),
        pass_level=bool(estimates[arms[0]]['late'][0] >= 0.80),
    )
    target = DATA / ('dune_engine_pretrain.json' if pretrain else 'dune_engine.json')
    content = json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n'
    if target.exists():
        require(target.read_text() == content, 'score drift')
    else:
        target.write_text(content)
    print(result['games'], result['pass_difference'], result['pass_level'])
    for a in arms:
        print(a, {k: round(v[0], 4) for k, v in estimates[a].items()})


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrain', action='store_true')
    main(parser.parse_args().pretrain)
