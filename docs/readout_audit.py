#!/usr/bin/env python3
"""Independent checks for the readout vs recurrent capacity manuscript.
Run with Python 3 and NumPy: python3 readout_audit.py
No author data or training logs are loaded. All numerical examples below use
symbolic input cubes or explicitly seeded artificial coefficients, in float64.
The 0-offset collision test uses exact integer signatures, not float equality.
"""
from itertools import product, permutations, combinations
from collections import defaultdict, Counter
from math import prod, pi, sin, cos
import numpy as np


def cube(n):
    return np.asarray(list(product((-1, 1), repeat=n)), dtype=float)


def rotation(t):
    q = np.zeros((6, 6))
    for k in range(3):
        u = (2*k+1)*pi/6 + t
        q[2*k:2*k+2, 2*k:2*k+2] = [[cos(u), -sin(u)], [sin(u), cos(u)]]
    return q


E = np.tile([1., 0.], 3)/np.sqrt(3)


def writes(t, n=6):
    q = rotation(t)
    return np.column_stack([np.linalg.matrix_power(q, j) @ E
                            for j in reversed(range(n))])


F = writes(0.)


def simulate(rows, t):
    """One row for each history. Inputs can already include per-event decay."""
    q = rotation(t)
    h = np.zeros((len(rows), 6))
    for col in rows.T:
        h = h @ q.T + col[:, None] * E
    return h


def fold(tx, ty, a, d, W):
    """Private ring parameters to an offset-zero shared basis, Eqs. (4),(6).
    a, d have shape (6,) and W has shape (6,6), with x-region on rows.
    Use the same age weights in both architectures. Preserve signs and routes.
    """
    A, B = F.T @ writes(tx), F.T @ writes(ty)
    return A.T @ a, B.T @ d, A.T @ W @ B


def score(x, y, params, bias=0.):
    a, d, W = params
    return bias + x @ a + y @ d + np.sum((x @ W)*y, axis=1)


def old_minimum(params, bias):
    """Exact min of x2*f over all 4096 canonical inputs for an A or B key.
    The supplied coefficients must absorb the key sign and mixture and act
    on raw canonical signs at rho=1. This is an offline, rule-aware audit.
    """
    a, d, W = params
    x = cube(6)
    return np.min(x[:, 1]*(bias + x @ a) - np.abs(d + x @ W).sum(axis=1))


def six_writes():
    data = cube(12)
    rng = np.random.default_rng(20261223)
    maxerr, margin_err = 0., 0.
    assert np.max(abs(F.T @ F-np.eye(6))) < 1e-12
    # 32 artificial pairs. Last pair also exercises a singular private matrix.
    for i in range(32):
        raw, mapped = [], []
        for k in range(2):
            tx, ty = rng.uniform(-.6, .6, size=2)
            if i == 31 and k == 1:
                tx = pi/6
            params = rng.normal(size=6), rng.normal(size=6), rng.normal(size=(6, 6))
            raw.append((tx, ty, params))
            mapped.append(fold(tx, ty, *params))
        bias = rng.normal()
        alpha = pi/12
        comb = tuple(sin(alpha)*aa + cos(alpha)*bb
                     for aa, bb in zip(*mapped))
        for rho in (1., .97):
            # Valid ages for the alternating LR schedule, with no added delay.
            x = data[:, :6] * rho**np.arange(55, 14, -8)
            y = data[:, 6:] * rho**np.arange(51, 10, -8)
            private = [score(simulate(x, tx)@F, simulate(y, ty)@F, params)
                       for tx, ty, params in raw]
            old = bias + sin(alpha)*private[0] + cos(alpha)*private[1]
            new = score(x, y, comb, bias)
            maxerr = max(maxerr, float(np.max(np.abs(old-new))))
            if rho == 1.:
                margin_err = max(margin_err, float(abs(
                    old_minimum(comb, bias) - np.min(x[:, 1]*old))))
    assert maxerr < 1e-10 and margin_err < 1e-10
    print('32 synthetic ring pairs x 2 retentions x 4096 inputs')
    print('  Max folded logit error = %.4g, worst margin error = %.4g' %
          (maxerr, margin_err))
    # Growth without a sign switch can express all hybrid queries.
    a, b = data[:, 1], data[:, 5]*data[:, 6]
    base = a
    c = -(1+sin(alpha))*a/cos(alpha)
    d = (b-sin(alpha)*a)/cos(alpha)
    assert np.allclose(sin(alpha)*base + cos(alpha)*c, -a)
    assert np.allclose(sin(alpha)*base + cos(alpha)*d, b)
    print('  Three scores, no sign operation: all hybrid targets expressible')
    # A single score attains the e_A=0 envelope S_D=0.5 on both axes.
    s = a + .5*b
    good = ((s > -1) == (b > 0)).reshape((2,)*12)
    assert np.all((s > 0) == (a > 0))
    for ax in (5, 6):
        assert np.all(good, axis=ax).mean() == .5
    print('  One score at two thresholds: A=1, D pair scores=0.5,0.5')


def seven_writes():
    z = cube(7)
    signatures = defaultdict(Counter)
    for row in z.astype(int):
        signatures[tuple(row[1:6]) + (row[6]-row[0],)][row[0]] += 1
    best = sum(max(c.values()) for c in signatures.values())
    assert best == 96
    # Use the actual recurrence and solve F_theta z = h.
    t = pi/8
    h = simulate(z, t)
    observed = -np.linalg.solve(writes(t), h.T)[0]
    ref = 4*sin(t)*z[:, 0] - z[:, 1]
    assert np.max(abs(observed-ref)) < 1e-12
    assert np.all(np.sign(observed) == z[:, 0])
    print('7 writes: fixed theta=0 Bayes %d/128, one ring theta=pi/8 %d/128' %
          (best, np.count_nonzero(np.sign(observed) == z[:, 0])))
    print('  Min unnormalized signed margin = %.9f' % min(observed*z[:, 0]))


def diagnostic():
    a, b = cube(2).T
    rules = np.stack([a, -a, b, -b, a*b, -a*b])
    for cols in combinations(range(4), 3):
        assert len(np.unique(rules[:, cols], axis=0)) == 6
    assert all(sum(np.tile(target, 4) == 1) == 8 for target in rules)
    print('Any three rows distinguish the six signed rules on a known pair.')
    print('Constant first-window actions + perfect later decisions:', 8+8+480,
          '/512 (analytical counterfactual, no retraining)')
    # Independent fair nuisances, 4 complete quartets with fixed intervention axes.
    # After one L1 step, units of eta/100 give target 68 and nuisance
    # weights 0, +/-18, +/-68 (four Rademacher signs per nuisance).
    mass = {-68: 1, -18: 4, 0: 6, 18: 4, 68: 1}
    dist = Counter()
    for sample in product(mass, repeat=5):
        dist[68 + sum(sample)] += prod(mass[v] for v in sample)
    n = 16**5
    assert sum(dist.values()) == n
    half = (sum(v for k, v in dist.items() if k > 0) + .5*dist[0])/n
    print('Ideal one-step singleton probe: half-tie %.6f%%, ties %.6f%%' %
          (100*half, 100*dist[0]/n))


def counts():
    parity = Counter(sum(j-i for i, j in enumerate(left)) % 2
                     for left in combinations(range(12), 6))
    totals = Counter()
    for order in permutations(range(4)):
        words = [[int(order.index(i) < k) for i in range(4)] for k in range(5)]
        total = sum(max(sum(u == v for u, v in zip([a, a, b, c], w))
                        for w in words) for a, b, c in product([0, 1], repeat=3))
        totals[total] += 1
    assert parity == {0: 472, 1: 452} and totals == {26: 12, 27: 8, 28: 4}
    print('Even/odd schedules:', dict(parity), '24 threshold orders:', dict(totals))
    print('Paired two-sided tests (14:0, 16:0):', 2/2**14, 2/2**16)
    print('Table 5 predicted margin at delay 127:', .3256 * .97**254)


if __name__ == '__main__':
    counts()
    six_writes()
    seven_writes()
    diagnostic()
    print('All assertions passed. No author checkpoints were used.')
