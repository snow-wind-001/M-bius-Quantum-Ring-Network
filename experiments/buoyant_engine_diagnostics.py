"""Additional same-purchase diagnostics. The learner is told one task boundary."""

from __future__ import annotations

import json

import numpy as np

from experiments.buoyant_engine import (
    DATA,
    OUT,
    ROOT,
    SEEDS,
    TEXT,
    TEXTFILE,
    Student,
    digest,
    require,
)
from experiments.buoyant_engine_score import Exam, answer, reach
from mqr.studies.buoyant_engine import WIDTH, rule

PLAN = ROOT / 'analysis/buoyant_engine_diagnostic_plan.md'
LOCK = '8588a13dec90629b13efe0c084f85a45083894c9d4dc50c84850441eeefe7e32'
OUTPUT = DATA / 'buoyant_engine_diagnostic.json'
METHODS = ('both', 'weights', 'covariance', 'clear', 'prior', 'prior_clear', 'oracle')
CONTROL = dict(
    weights='clear',
    covariance='clear',
    both='clear',
    prior='prior_clear',
    oracle='both',
    prior_clear='clear',
)


def replay(row: dict, method: str, exam: Exam) -> dict:
    baseline = (
        np.array([rule(x) for x in np.eye(WIDTH)]) if method.startswith('prior') else np.zeros(WIDTH)
    )
    oracle = method == 'oracle'
    s = Student('unprotected')
    for h in s.heads:
        h.w[:] = baseline
    events = [e for g in row['games']['active'] for e in g['events']]
    hits, curves, initial, final = [], [], [], []
    for j, e in enumerate(events[:48]):
        if j == 24:
            for h in s.heads:
                if method in ('covariance', 'clear', 'prior_clear'):
                    h.w[:] = baseline
                if method in ('weights', 'clear', 'prior_clear'):
                    h.p[:] = np.eye(WIDTH)
        op, k = row['stream'][j]
        if j in (24, 36):
            initial.append(exam.test(s, op, oracle))
            curve = [initial[-1].mean()]
        x = np.array(e['x'])
        buy = e['proposals'][0][1]
        decision = s.offer(op if oracle else e['code'], x, same=buy)
        if method == 'both':
            require(list(decision) == e['proposals'][2], 'same-information shadow changed')
        ok = decision[0] == answer(op, e['pair'], e['verdict'])
        s.settle(ok if buy else None)
        if j >= 24:
            hits.append(int(ok))
            if buy:
                curve.append(exam.test(s, op, oracle).mean())
            if j in (35, 47):
                final.append(exam.test(s, op, oracle))
                curves.append(reach(np.array(curve)))
    require(s.fee == row['fees']['active'], 'different label budget')
    return dict(
        online=np.mean(hits),
        initial=np.mean(initial, 0),
        final=np.mean(final, 0),
        n80=int((np.array(curves)[:, 0] < 13).sum()),
        stable=int((np.array(curves)[:, 1] < 13).sum()),
        fee=s.fee,
    )


def main() -> None:
    require(digest(PLAN) == LOCK, 'protocol')
    raw = json.loads(OUT.read_text())
    text = json.loads(TEXTFILE.read_text())
    codes = np.array([[text['scores'][phrase]['code'] for phrase in row] for row in TEXT])
    exam = Exam(raw, codes)
    rows = {m: [replay(raw['streams'][str(seed)], m, exam) for seed in SEEDS] for m in METHODS}
    rng = np.random.default_rng(27627)

    def weight(n):
        return rng.multinomial(n, np.full(n, 1 / n), 5000) / n

    sw, bw = weight(len(SEEDS)), weight(len(exam.x))

    def estimate(m):
        sample = sw @ m
        if sample.ndim == 2:
            sample = (sample * bw).sum(1)
        return [float(m.mean()), *np.quantile(sample, [0.025, 0.975]).tolist()]

    score = {
        m: dict(
            n80=sum(r['n80'] for r in rows[m]),
            stable=sum(r['stable'] for r in rows[m]),
            paid=sum(r['fee'] for r in rows[m]),
        )
        for m in METHODS
    }
    for k in ('online', 'initial', 'final'):
        matrix = {m: np.array([r[k] for r in rows[m]]) for m in METHODS}
        for m in METHODS:
            score[m][k] = estimate(matrix[m])
            if m in CONTROL:
                score[m][k + '_delta'] = estimate(matrix[m] - matrix[CONTROL[m]])
        score['both'][k + '_minus_weights'] = estimate(matrix['both'] - matrix['weights'])
    out = dict(plan=LOCK, archive=digest(OUT), comparison=CONTROL, scores=score)
    content = json.dumps(out, indent=2, allow_nan=False) + '\n'
    if OUTPUT.exists():
        require(OUTPUT.read_text() == content, 'diagnostics changed')
    else:
        OUTPUT.write_text(content)
    for m, s in score.items():
        print(m, {k: round(v[0], 4) if isinstance(v, list) else v for k, v in s.items()})


if __name__ == '__main__':
    main()
