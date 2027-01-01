"""E14. Small exact routing and preconditioning checks, with no fitted data."""
from __future__ import annotations

from fractions import Fraction as F
import json
from math import comb
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name('results') / 'buoy_theory.json'


def routing_envelope(actions: np.ndarray, truth: np.ndarray, target: np.ndarray,
                     choice: np.ndarray) -> dict:
    """Evaluate signed [questions, 2, rows] actions against [questions, rows] truth.

    Target and choice are [questions] arrays of binary skill indices. Evaluator only.
    """
    actions, truth, target, choice = map(np.asarray, (actions, truth, target, choice))
    if actions.ndim != 3 or actions.shape[1] != 2 or not actions.size:
        raise ValueError('Expected two actions on at least one question and row')
    n, _, k = actions.shape
    if (truth.shape != (n, k) or np.any(np.abs(actions) != 1) or np.any(np.abs(truth) != 1)
            or any(a.shape != (n,) or a.dtype.kind not in 'iu' or np.any((a < 0) | (a > 1))
                   for a in (target, choice))):
        raise ValueError('Invalid signs or option indices')
    disagreement = actions[:, 0] != actions[:, 1]
    wrong_base = actions[np.arange(n), target] != truth
    wrong_route = choice != target
    n_bad = int(wrong_route.sum())
    impact = disagreement.sum(1) - 2*(disagreement & wrong_base).sum(1)
    baseline = int(wrong_base.sum())
    loss = int((actions[np.arange(n), choice] != truth).sum())
    if loss != baseline + int(impact[wrong_route].sum()):
        raise ArithmeticError('Error decomposition failed')
    ordered = np.sort(impact)
    return dict(rows=n*k, route_errors=n_bad, disagreement=int(disagreement.sum()),
                base_errors=baseline, action_errors=loss,
                switch_impact=impact.tolist(), lower=baseline+int(ordered[:n_bad].sum()),
                upper=baseline+int(ordered[n-n_bad:].sum()))


def votes(rows: int, diff: int, bad: int, buy: int, noise: F) -> dict[tuple[int, int], F]:
    """Exact P(number of dissimilar rows, votes for the intended skill).

    Draw uniformly without replacement. Noise flips each signed verdict independently.
    """
    if not 0 <= bad <= diff <= rows or not 0 <= buy <= rows or not 0 <= noise <= 1:
        raise ValueError('Invalid sample or noise')
    noise = F(noise)
    out = {}
    for m in range(max(0, buy-rows+diff), min(diff, buy)+1):
        for u in range(max(0, m-diff+bad), min(bad, m)+1):
            count = comb(bad, u)*comb(diff-bad, m-u)*comb(rows-diff, buy-m)
            draw = F(count, comb(rows, buy))
            for lost in range(m-u+1):
                for gained in range(u+1):
                    flips = lost + gained
                    mass = (draw * comb(m-u, lost) * comb(u, gained)
                            * noise**flips * (1-noise)**(m-flips))
                    key = (m, m-u-lost+gained)
                    if mass:
                        out[key] = out.get(key, F(0)) + mass
    if sum(out.values()) != 1:
        raise ArithmeticError('Not a probability distribution')
    return out


def map_error(mass: dict[tuple[int, int], F], prior: F, odds: F = F(19)) -> dict[str, F]:
    """MAP error conditional on true option, half credit for ties. Assumed likelihood odds."""
    if not 0 < prior < 1 or odds <= 1:
        raise ValueError('Nondegenerate prior and favorable likelihood required')
    wrong = tied = empty = F(0)
    for (m, support), p in mass.items():
        left = F(prior) * F(odds)**(2*support-m)
        wrong += p * (left < 1-prior)
        tied += p * (left == 1-prior)
        empty += p * (m == 0)
    return dict(wrong=wrong, tied=tied, error=wrong+tied/2, no_disagreement=empty)


def mean_update(mass: dict[tuple[int, int], F], prior: F, odds: F = F(19)) -> F:
    """Mean gradient coefficient on the intended minus alternate feature, before step size."""
    if not 0 < prior < 1 or odds <= 1:
        raise ValueError('Nondegenerate prior and favorable likelihood required')
    value = F(0)
    for (m, support), probability in mass.items():
        pos = F(prior) * F(odds)**(2*support-m)
        value += probability * (pos/(pos+1-prior) - prior)
    return value


def cyclic_selection(actions: np.ndarray) -> np.ndarray:
    """Number of uniform starting rows leading to each maximally balanced column [K,n]."""
    if (actions.ndim != 2 or not actions.size or not np.all(np.abs(actions) == 1)):
        raise ValueError('Expected signed actions')
    costs = np.abs(actions.sum(0))
    best = np.flatnonzero(costs == costs.min())
    counts = np.zeros(len(costs), int)
    counts[best] = best - np.roll(best, 1)
    counts[best[0]] += len(costs)
    return counts


def channel_bound(n_options: int, buy: int, noise: F) -> F:
    """Upper bound for uniform prior and independent noisy answers to fixed binary tests."""
    if n_options < 1 or buy < 0 or not 0 <= noise <= F(1, 2):
        raise ValueError('Invalid channel settings')
    return min(F(1), (2*(1-F(noise)))**buy/n_options)


def metric_step(metric: np.ndarray, anchors: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Unit step for a gradient [d] and SPD inverse metric [d,d] under anchors [r,d]."""
    m, a, g = (np.asarray(x, dtype=np.float64) for x in (metric, anchors, gradient))
    if (g.ndim != 1 or not g.size or m.shape != (g.size, g.size)
            or a.ndim != 2 or a.shape[1] != g.size
            or any(not np.isfinite(x).all() for x in (m, a, g))
            or not np.allclose(m, m.T, atol=1.e-13, rtol=1.e-13)):
        raise ValueError('Expected finite compatible arrays and a symmetric inverse metric')
    left = np.linalg.cholesky(m)
    v = left.T @ g
    if len(a):
        _, s, vt = np.linalg.svd(a @ left, full_matrices=False)
        q = vt[s > s[0]*1.e-12]
        v -= q.T @ (q @ v)
    return -left @ v


def projection_example() -> dict:
    """One past direction augments the identity. Report ascent and anchor violations."""
    m = np.eye(2) + np.ones((2, 2))
    a = np.array([[1., 0.]])
    p = np.eye(2) - a.T @ a
    g = np.array([-3., 1.])
    cases = {'project_after': -p @ m @ g, 'project_before': -m @ p @ g,
             'double_projection': -p @ m @ p @ g, 'metric': metric_step(m, a, g)}
    out = {}
    for name, step in cases.items():
        out[name] = dict(step=step.tolist(), drift=float(np.linalg.norm(a @ step)),
                         slope=float(g @ step),
                         objective=float(g @ step + .5*step @ np.linalg.solve(m, step)))
    return out


def equal_step_example() -> dict:
    """Finite quadratic examples. History helps or hurts at identical Euclidean step norm."""
    g = np.array([0., 1., 1.])
    a = np.array([[1., 0., 0.]])
    out = {}
    for name, m in [('isotropic', np.eye(3)), ('matched', np.diag([1., 1., .1])),
                    ('reversed', np.diag([1., .1, 1.]))]:
        direction = metric_step(m, a, g)
        step = direction / np.linalg.norm(direction)
        out[name] = dict(step=step.tolist(), slope=float(g @ step),
                         loss_change=float(g @ step + .5*step @ np.diag([1., 1., 10.]) @ step))
    return out


def run() -> dict:
    """Return analytic examples. No student traces or data files are read."""
    h0 = np.ones((3, 32), int)
    h1 = h0.copy()
    truth = h0.copy()
    for i, (d, b) in enumerate(((16, 2), (4, 3), (0, 0))):
        h1[i, :d] *= -1
        truth[i, :b] *= -1
    impact = routing_envelope(np.stack([h0, h1], axis=1), truth, np.zeros(3, int),
                              np.array([0, 1, 0]))
    # Uniform draws from the full window, from its disagreement set, or a fixed bad pair.
    policies = {'random_2': (32, 16, 2, 2), 'diff_1': (16, 16, 2, 1),
                'diff_2': (16, 16, 2, 2), 'bad_first_2': (2, 2, 2, 2)}
    table = {}
    for noise in [F(0), F(1, 20)]:
        table[str(noise)] = {}
        for name, args in policies.items():
            mass = votes(*args, noise)
            result = map_error(mass, F(1, 2))
            for p in (F(1, 2), F(19, 20)):
                result[f'mean_update_at_{p}'] = mean_update(mass, p)
            table[str(noise)][name] = {k: str(v) for k, v in result.items()}
    prior = {str(p): str(map_error(votes(2, 2, 0, 2, F(0)), p)['error'])
             for p in (F(1, 1000), F(1, 362), F(1, 20))}
    counts = cyclic_selection(np.stack([h0[0], h1[0]]))
    scan = dict(counts=counts.tolist(), unflipped_error=str(F(int(counts[:2].sum()), 32)),
                uniform_diff_error='1/8')
    return dict(scope='synthetic finite checks only', routing=impact, map=table,
                scan=scan, four_options_one_bit=str(channel_bound(4, 1, F(1, 20))),
                two_clean_map_error=prior, projection=projection_example(),
                equal_norm=equal_step_example())


if __name__ == '__main__':
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False)+'\n')
