"""Recompute E36 from rank cards with FIFO history and reduced-space optimization."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from analysis.pier_engine_check import AT, BASE, L, M, R, digest, observation, timing, training
from experiments.reef_engine_dev import save

OUT = BASE / 'cove_engine_check.json'
D = 106


def solve(data: tuple, center: np.ndarray, penalty: np.ndarray, z: np.ndarray) -> tuple:
    """Minimize over x with w = center + Z x. No saddle-point system."""
    cards, labels = data
    signed = (M @ cards)[labels != 0] * labels[labels != 0, None]
    f = signed @ z
    offset = signed @ center
    h0 = z.T @ penalty @ z

    def value(v: np.ndarray) -> float:
        return .5 * v @ h0 @ v + np.logaddexp(0., -4. * (offset + f @ v)).sum() / 1920.

    x = np.zeros(z.shape[1])
    for _ in range(30):
        p = .5 * (1. - np.tanh(2. * (offset + f @ x)))
        h = h0 + (f.T * (p * (1. - p))) @ f / 120.
        g = h0 @ x - (p @ f) / 480.
        step = np.linalg.solve(h, g)
        if np.linalg.norm(step) < 1.e-6:
            return center + z @ x, h
        a = 1.
        while value(x - a * step) > value(x) - 1.e-4 * a * (step @ g):
            a *= .5
            if a < 1.e-10:
                raise ArithmeticError('line search')
        x -= a * step
    raise ArithmeticError('convergence')


def precisions(base: np.ndarray, z: np.ndarray, seed: int) -> dict:
    """An independent implementation of the estimators via spectral synthesis."""
    eig, u = np.linalg.eigh(base)
    eig[:-8] = eig[:-8].mean()
    n = z.shape[1]
    q, r = np.linalg.qr(np.random.default_rng(3600000 + seed).normal(size=(n, n)))
    q = q @ np.diag(np.sign(np.diag(r)))
    # Only the free-space precision is relevant. No need to construct a full rotation.
    v = z @ q @ z.T
    return dict(keep=base, reset=.01 * np.eye(D), diagonal=np.diag(base.diagonal()),
                rank8=(u * eig) @ u.T, spin=v @ base @ v.T)


def evaluate(seed: int, stream: dict, exam: tuple, report: dict, i: int) -> dict:
    x, labels, ties = exam
    s, t = [k - 1 for k in stream['order']]
    src = training(stream['paths']['common'], True)
    w, h = solve(src, np.eye(D)[0], .01 * np.eye(D), np.eye(D))
    rows = src[0][:, 1] - src[0][:, 0]
    eligible = rows[(rows @ w) * src[1][:, 0] > 0]
    c = eligible[np.argsort(abs(eligible @ w))[:3]]
    assert c.shape == (3, D) and np.linalg.cond(c) < 1.e4
    z = np.linalg.qr(c.T, mode='complete')[0][:, 3:]
    errors = {}

    def correct(target: int, params: np.ndarray) -> np.ndarray:
        margin = (x[:, target] @ params.T).transpose(2, 0, 1) @ M.T
        pred = (margin > 0.) | ((margin == 0.) & ties)
        return (pred == (labels[:, target] > 0)) & (labels[:, target] != 0)

    for mode, prior in precisions(h, z, seed).items():
        dst = training(stream['paths'][mode], True)
        assert len(dst[0]) == 12 and len(src[0]) == 24
        steps = [w]
        for j in range(1, 13):
            v, _ = solve(tuple(part[:j] for part in dst), w, prior, z)
            steps.append(v)
        steps = np.stack(steps)
        old = .5 * (steps + w)
        drift = float(np.max(abs((old - w) @ c.T)))
        assert drift < 1.e-10
        now, past = correct(t, steps), correct(s, old)
        record = report['trials'][mode][i]
        for name, good, task in [('curve', now, t), ('old_curve', past, s)]:
            rates = good.sum(axis=(1, 2)) / np.count_nonzero(labels[:, task])
            np.testing.assert_allclose(rates, record[name], rtol=0., atol=1.e-12)
        both = now[-1] & past[-1]
        for sign, key in ((-1, 'joint'), (1, 'agreement')):
            mask = (labels[:, s] * labels[:, t]) == sign
            assert abs(both[mask].mean() - record[key]) < 1.e-12
        errors[mode] = drift
    return errors


def main() -> None:
    path = BASE / 'cove_engine_games.json'
    score = BASE / 'cove_engine.json'
    raw = json.loads(path.read_text())
    data = json.loads(score.read_text())
    assert digest(path) == data['raw']
    ledger = Counter()
    divergent = Counter()
    for record in raw['streams'].values():
        for mode, games in record['paths'].items():
            for idx, g in enumerate(games):
                assert g['history'][-2:] == [100, 100]
                ledger['games'] += 1
                if mode != 'common':
                    other = record['paths']['keep'][idx]
                    divergent[mode] += int(other['history'] != g['history'])
                for t, e in zip(AT, g['events'], strict=True):
                    assert e['choices'][e['pick']] == g['history'][t]
                    assert (e['ranks'] is not None) == (e['buy'] or g['review'])
                    ledger['paid' if e['buy'] else 'audit' if g['review'] else 'skipped'] += 1
    assert ledger == Counter(games=1128, paid=2016, audit=2112, skipped=4896)
    cases = [c for f in raw['tests'].values() for c in f]
    x = np.stack([observation(c['history'], c['choices']) for c in cases])
    label = np.sign(np.array([c['ranks'][1:] for c in cases]) @ M.T)
    menus = np.array([c['choices'] for c in cases])
    ties = menus[:, R] < menus[:, L]
    measures = [evaluate(seed, raw['streams'][str(seed)], (x, label, ties), data, i)
                for i, seed in enumerate(data['seeds'])]
    times = {mode: timing(rows) for mode, rows in data['trials'].items()}
    report = dict(code=digest(Path(__file__)), score=digest(score), raw=digest(path),
                  ledger=dict(ledger), exams=len(cases), divergence=dict(divergent), timing=times,
                  max_drift={k: max(a[k] for a in measures) for k in measures[0]})
    save(OUT, report)
    print(ledger, divergent, report['max_drift'])


if __name__ == '__main__':
    main()
