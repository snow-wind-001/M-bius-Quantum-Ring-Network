"""Blind paired exams. Only the decision-time student receives paid correctness bits."""

from __future__ import annotations

import json

import numpy as np

from experiments.buoyant_engine import (
    ARMS,
    AT,
    DATA,
    OUT,
    SEEDS,
    SHADOW,
    TEXT,
    TEXTFILE,
    Student,
    answer,
    digest,
    require,
)
from mqr.go import GoBoard
from mqr.studies.buoyant_engine import DIST, rule

RESULT = DATA / 'buoyant_engine.json'
ALL = ARMS + SHADOW
INDICATORS = (
    'fee',
    'early_fee',
    'late_fee',
    'online',
    'early_online',
    'late_online',
    'late_first',
    'revisit',
    'early_before',
    'early_after',
    'late_before',
    'late_after',
    'late_oracle_route',
    'old_end',
    'old_delta',
    'old_worst_drop',
    'late_n80_cap',
)


def tie(op: int, row: dict) -> bool:
    a, b = row['verdict']['probabilities']
    d, e = DIST[row['verdict']['ref'], row['pair']]
    return a == b if op < 2 else bool(d == e)


class Exam:
    """Shared, external board and language panels. Outputs never go into buying or training."""

    def __init__(self, raw: dict, codes: np.ndarray):
        boards = list(raw['panels'].values())
        self.codes = codes
        self.x = np.array([b['x'] for b in boards])
        self.y = np.array([[answer(op, b['pair'], b['verdict']) for b in boards] for op in range(4)])
        self.ties = np.array([[tie(op, b) for b in boards] for op in range(4)])
        self.rule = np.array([rule(x) for x in self.x])

    def test(self, s: Student, op: int, oracle: bool = False) -> np.ndarray:
        # The oracle is a post-hoc readout diagnostic on the same trained weights.
        def predict(c):
            v = self.rule if s.mode == 'fixed' else self.x @ s.head(c).w
            return (v * (1 - 2 * (c % 2)) > 0) == self.y[op]

        return np.mean([predict(c) for c in ([op] if oracle else self.codes[op, 2:])], axis=0)


def reach(curve: np.ndarray) -> tuple:
    """True first and sustained crossings over the actual paid path. 13 denotes censored."""
    hits = curve >= 0.8
    first = next((n for n, ok in enumerate(hits) if ok), 13)
    stable = next((n for n in range(len(hits)) if hits[n:].all()), 13)
    return int(first), int(stable)


def session(row: dict, arm: str, exam: Exam) -> dict:
    driver, k = ('active', 1 + SHADOW.index(arm)) if arm in SHADOW else (arm, 0)
    events = [e for g in row['games'][driver] for e in g['events']]
    s = Student(arm)
    tasks = [row['stream'][12 * i][0] for i in range(4)]
    require(len(set(tasks)) == 4, 'curriculum')
    paid, online, steps = [], [], []
    old, trend = [], []
    before, after, oracle, curves = [], [], [], []
    no_tie, exam_no_tie = [], []
    ties = [0, 0]
    max_anchors, peak = 0, 0
    snapshots = []
    for j, e in enumerate(events):
        op, text = row['stream'][j]
        require(e['code'] == exam.codes[op, text], 'incorrect parsing')
        if j < 48 and j % 12 == 0:
            before.append(exam.test(s, op))
            curve = [float(before[-1].mean())]
            if j == 24:
                old = [exam.test(s, q) for q in tasks[:2]]
        forced = e['proposals'][0][1] if arm in ('matched', 'unprotected') else None
        proposal = s.offer(e['code'], np.array(e['x']), review=j >= 48, same=forced)
        require(list(proposal) == e['proposals'][k], 'decision changed')
        correct = int(proposal[0] == answer(op, e['pair'], e['verdict']))
        require(correct == e['correct'][k], 'incorrect grade')
        buy = proposal[1]
        step = s.settle(bool(correct) if buy else None)
        require(list(step) == e['steps'][k], 'step changed')
        paid.append(int(buy))
        online.append(correct)
        if tie(op, e):
            ties[op // 2] += 1
        elif j < 48:
            no_tie.append(correct)
        if buy:
            steps.append(step)
            curve.append(float(exam.test(s, op).mean()))
            if j >= 24:
                trend.append([exam.test(s, q) for q in tasks[:2]])
        if j < 48 and j % 12 == 11:
            curves.append(curve)
            after.append(exam.test(s, op))
            oracle.append(exam.test(s, op, True))
            exam_no_tie.append(float(after[-1][~exam.ties[op]].mean()))
        for h in s.heads:
            if len(h.anchors) > max_anchors:
                max_anchors = len(h.anchors)
        snapshots.append(sum(len(h.anchors) for h in s.heads))
        # Live float64 array payloads, binary examples counted separately from Python metadata.
        peak = max(
            peak,
            sum(
                h.w.nbytes
                + h.p.nbytes
                + h.anchors.nbytes
                + h.q.nbytes
                + (0 if h.values is None else h.values.nbytes)
                + sum(a.nbytes + 1 for a, _ in h.examples)
                for h in s.heads
            ),
        )
    require(s.fee == row['fees'][arm] == sum(paid) and not sum(paid[48:]), 'billing')
    old = np.array(old)
    checkpoints = np.stack([old] + trend)
    drop = np.maximum(old.mean(-1) - checkpoints.mean(-1), 0).max(0)
    o = np.array(online[:48]).reshape(4, 12)
    bills = np.array(paid[:48]).reshape(4, 12).sum(1)
    before, after, oracle = map(np.array, (before, after, oracle))
    reaches = np.array([reach(np.array(c)) for c in curves])
    by_stage = [
        dict(
            op=q,
            paid=int(bills[i]),
            correct=int(o[i].sum()),
            before=curves[i][0],
            after=curves[i][-1],
            oracle=float(oracle[i].mean()),
            n80=int(reaches[i, 0]),
            stable=int(reaches[i, 1]),
            curve=curves[i],
        )
        for i, q in enumerate(tasks)
    ]
    return dict(
        fee=s.fee,
        early_fee=bills[:2].sum(),
        late_fee=bills[2:].sum(),
        online=o.mean(),
        early_online=o[:2].mean(),
        late_online=o[2:].mean(),
        late_first=o[2:, 0].mean(),
        revisit=np.mean(online[48:]),
        early_before=before[:2].mean(0),
        early_after=after[:2].mean(0),
        late_before=before[2:].mean(0),
        late_after=after[2:].mean(0),
        late_oracle_route=oracle[2:].mean(0),
        old_end=checkpoints[-1].mean(0),
        old_delta=(checkpoints[-1] - old).mean(0),
        old_worst_drop=drop.mean(),
        late_n80_cap=reaches[2:, 0].mean(),
        steps=steps,
        tiers=by_stage,
        ties=ties,
        exam_no_tie=exam_no_tie,
        online_no_tie=no_tie,
        peak=peak,
        saved=snapshots[-1],
        max_anchors=max_anchors,
    )


def table(rows: list) -> dict:
    out = {}
    steps = np.array([step for row in rows for step in row['steps']])
    out.update(
        total_paid=int(sum(row['fee'] for row in rows)),
        steps=len(steps),
        mean_raw=float(steps[:, 0].mean()) if len(steps) else None,
        mean_step=float(steps[:, 1].mean()) if len(steps) else None,
        max_drift=float(steps[:, 2].max()) if len(steps) else None,
        nonzero_steps=int((steps[:, 1] > 1.0e-10).sum()) if len(steps) else 0,
        peak_persistent_bytes=max(row['peak'] for row in rows),
        saved=[row['saved'] for row in rows],
        ties=np.sum([row['ties'] for row in rows], axis=0).tolist(),
        exam_nonties_late=float(np.mean([r['exam_no_tie'][2:] for r in rows])),
        online_nonties=float(np.mean([x for r in rows for x in r['online_no_tie']])),
    )
    out['by_stage'] = [row['tiers'] for row in rows]

    def subset(entries):
        return dict(
            n=len(entries),
            paid=float(np.mean([e['paid'] for e in entries])),
            online=float(np.mean([e['correct'] for e in entries]) / 12),
            before=float(np.mean([e['before'] for e in entries])),
            after=float(np.mean([e['after'] for e in entries])),
            oracle=float(np.mean([e['oracle'] for e in entries])),
            n80_cap=float(np.mean([e['n80'] for e in entries])),
            n80=int(sum(e['n80'] < 13 for e in entries)),
            stable=int(sum(e['stable'] < 13 for e in entries)),
            final80=int(sum(e['after'] >= 0.8 for e in entries)),
        )

    out['stages'] = [subset([r['tiers'][t] for r in rows]) for t in range(4)]
    out['early'] = subset([e for r in rows for e in r['tiers'][:2]])
    out['late'] = subset([e for r in rows for e in r['tiers'][2:]])
    out['operations'] = [
        subset([e for r in rows for e in r['tiers'] if e['op'] == q]) for q in range(4)
    ]
    return out


def comparison(data: dict, panels: int) -> dict:
    rng = np.random.default_rng(27627)

    def weight(n):
        return rng.multinomial(n, np.full(n, 1 / n), 5000) / n

    sw, bw = weight(len(SEEDS)), weight(panels)

    def estimate(x):
        m = sw @ x
        if x.ndim == 2:
            m = np.sum(m * bw, axis=1)
        return [float(x.mean()), *np.quantile(m, [0.025, 0.975]).tolist()]

    out = {arm: {} for arm in ALL}
    delta = {arm: {} for arm in ALL[1:]}
    for k in INDICATORS:
        mat = {arm: np.array([r[k] for r in data[arm]]) for arm in ALL}
        for arm in ALL:
            out[arm][k] = estimate(mat[arm])
            if arm != 'active':
                delta[arm][k] = estimate(mat['active'] - mat[arm])
    primary = delta['local']
    return dict(
        estimates=out,
        active_minus=delta,
        test=dict(
            save=primary['fee'][2] < 0,
            online=primary['late_online'][1] > -0.03,
            held=primary['late_after'][1] > -0.03,
        ),
    )


def board_key(history: list) -> tuple:
    b = GoBoard(10)
    for a in history:
        b.play(a)
    return tuple(b.board)


def main() -> None:
    raw = json.loads(OUT.read_text())
    text = json.loads(TEXTFILE.read_text())
    codes = np.array([[text['scores'][phrase]['code'] for phrase in row] for row in TEXT])
    exam = Exam(raw, codes)
    require(set(raw['streams']) == set(map(str, SEEDS)) and len(exam.x) == 192, 'extent')
    panels = {board_key(e['history']) for e in raw['panels'].values()}
    boards = set()
    games = {}
    for arm in ARMS:
        matches = [g for row in raw['streams'].values() for g in row['games'][arm]]
        scores = np.array([g['score'] for g in matches])
        for g in matches:
            require(g['history'][-2:] == [100, 100], 'terminal')
            for t in AT:
                boards.add(board_key(g['history'][:t]))
        games[arm] = dict(
            n=len(matches),
            black=int(sum(scores > 0)),
            margin=float(scores.mean()),
            length=float(np.mean([len(g['history']) for g in matches])),
        )
    rows = {a: [session(raw['streams'][str(seed)], a, exam) for seed in SEEDS] for a in ALL}
    summary = dict(
        archive=digest(OUT),
        language=digest(TEXTFILE),
        plan=raw['plan'],
        seeds=list(SEEDS),
        codes=codes.tolist(),
        exam_ties=exam.ties.sum(1).tolist(),
        games=games,
        distinct_training=len(boards),
        distinct_exams=len(panels),
        overlap=len(boards & panels),
        gtp_calls=sum(4 * r['n'] for r in games.values()) + 192,
        seconds=raw['seconds'],
        qwen_seconds=text['seconds'],
        qwen_tokens=text['tokens'],
        stats={a: table(rows[a]) for a in ALL},
        **comparison(rows, len(exam.x)),
    )
    serialized = json.dumps(summary, separators=(',', ':'), allow_nan=False) + '\n'
    if RESULT.exists():
        require(RESULT.read_text() == serialized, 'score drift')
    else:
        RESULT.write_text(serialized)
    print(summary['test'], summary['games'], flush=True)
    for a in ALL:
        print(a, {k: round(v[0], 4) for k, v in summary['estimates'][a].items()})


if __name__ == '__main__':
    main()
