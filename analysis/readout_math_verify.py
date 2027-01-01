"""Finite witnesses for the capacity and feedback-order arguments. No training."""
from __future__ import annotations

import json
from itertools import combinations, product
from math import comb, cos, pi, prod
from pathlib import Path

import numpy as np

from docs.manuscript.artifact import staircase
from experiments.readout_capacity import encoder, ring, words

OUT = Path(__file__).resolve().parent / "results/readout_math.json"


def alias(d: int, n: int) -> dict:
    """Exhaust all words. Canonical coordinates are exact small integers."""
    r = n - d
    if not 0 <= r <= d:
        raise ValueError("The two-visit formula requires d <= n <= 2d")
    domain = words(n)
    state = domain @ ring(n, d=d).T
    decoded = state @ ring(d, d=d)
    difference = domain[:, d:] - domain[:, :r]
    canonical = np.column_stack((domain[:, r:d], difference))
    error = float(np.max(np.abs(decoded - canonical)))
    assert error < 1e-11
    # Both end points default to -1 on a zero difference.
    scores = np.column_stack((-difference, domain[:, r:d], difference))
    predictions = (scores > 0) == (domain > 0)
    count = len(np.unique(canonical, axis=0))
    assert count == 2**(d-r) * 3**r == int(predictions.all(axis=1).sum())
    assert int(predictions.sum()) * 2 == (2*n-r) * 2**n
    return dict(n=n, d=d, distinct=count, word=count / 2**n, mean=float(predictions.mean()),
                worst=float(predictions.mean(axis=0).min()), max_error=error)


def arrangement(n: int, d: int) -> int:
    """Construct every allowed strict pattern with a monic polynomial, over integers."""
    distinct = set()
    for k in range(min(n, d) + 1):
        for flips in combinations(range(1, n+1), k):
            roots = [2*i+1 for i in flips] + [0] * (d-k)
            values = [prod(2*t-z for z in roots) for t in range(1, n+1)]
            assert all(values)
            signs = [v > 0 for v in values] + [True]
            assert tuple(i+1 for i in range(n) if signs[i] != signs[i+1]) == flips
            distinct.add(tuple(signs[:-1]))
    assert len(distinct) == sum(comb(n, j) for j in range(min(n, d)+1))
    return len(distinct)


def dictionary(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Real scalar readout features without an intercept."""
    return np.column_stack((x, y, (x[:, :, None]*y[:, None, :]).reshape(len(x), -1)))


def projection() -> dict:
    """Check exact projected risk against independent least-squares fits on a full cube."""
    rng = np.random.default_rng(4313)
    x, y = np.split(words(8), 2, axis=1)
    source = dictionary(x, y)
    errors = []
    for s, t in product((1, 2, 4), repeat=2):
        u, v = rng.normal(size=(s, 4)), rng.normal(size=(t, 4))
        phi = dictionary(x @ u.T, y @ v.T)
        weights = rng.normal(size=(len(source.T), 5))
        truth = source @ weights
        fitted = phi @ (np.linalg.pinv(phi) @ truth)
        p, q = np.linalg.pinv(u) @ u, np.linalg.pinv(v) @ v
        for i, w in enumerate(weights.T):
            a, b, m = w[:4], w[4:8], w[8:].reshape(4, 4)
            residual = sum(float(np.sum(vv**2)) for vv in (a-p@a, b-q@b, m-p@m@q))
            errors.append(abs(residual - float(np.mean((truth[:, i]-fitted[:, i])**2))))
    assert max(errors) < 1e-10
    return {"scores_checked": len(errors), "max_mse_error": max(errors)}


def grouping() -> dict:
    """p=q=2. Exhaust all nuisance assignments for every partition of four cells."""
    cells = list(product((-1, 1), repeat=2))
    checks = 0
    for ids in product(range(4), repeat=4):
        # Canonical first appearance of a new context, yielding all 15 partitions.
        if any(g > max(ids[:i], default=-1)+1 for i, g in enumerate(ids)):
            continue
        total = 0
        for g in set(ids):
            batch = [cell for cell, key in zip(cells, ids) if key == g]
            total += sum(a for a, b in batch)**2 + sum(b for a, b in batch)**2
            total += 3 * sum(a*b for a, b in batch)**2
        energies = []
        for nuisances in product(cells, repeat=len(set(ids))):
            a, b = np.array(cells).T
            u, v = np.array([nuisances[j] for j in ids]).T
            design = dictionary(np.column_stack((a, u)), np.column_stack((b, v)))
            c = design.T @ (a*b)
            energies.append(int(c @ c) - 16)
        assert sum(energies) == len(energies) * total
        checks += 1
    assert checks == 15
    def surviving(k: int, dimensions: int) -> float:
        cutoff = 0.32*cos(pi/12)
        return dimensions * sum(comb(k, j) for j in range(k+1)
                                if abs(2*j-k)/k > cutoff) / 2**k
    return dict(partitions=checks, split=surviving(16, 45),
                axis=surviving(8, 5), product=surviving(8, 35))


def verify() -> dict:
    """Recheck the original frontier and new statements, keeping earlier artifacts intact."""
    original = staircase.verify()
    dual = encoder("dual", 12)
    err = float(np.max(np.abs(dual.T @ dual - np.eye(12))))
    assert err < 1e-12
    f = encoder("offset", 6)
    inputs = words(7)
    score = -(inputs @ encoder("offset", 7).T @ np.linalg.inv(f).T)[:, 0]
    margin = float(np.min(score * inputs[:, 0]))
    assert abs(margin - (4*np.sin(pi/8)-1)) < 1e-12
    return dict(projection=projection(), grouping=grouping(),
                base=[alias(6, n) for n in range(6, 13)],
                regions={str(d): arrangement(12, d) for d in range(13)},
                offset_margin=margin, dual_error=err, original_steps=len(original["frontier"]),
                original_local_checks=original["rank_assignments"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires enabled assertions")
    audit = verify()
    OUT.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(OUT, audit["projection"], audit["grouping"], audit["regions"])
