"""Ex post capacity of one convex mixing coefficient for each E42 menu, with exact ties."""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.tide43_error import DATA, L, R, OUT, choose, gaps, interval, require, sources

DEST = DATA/'tide43_error_path.json'


def best_count(first: np.ndarray, second: np.ndarray, tie: np.ndarray, truth: np.ndarray) -> int:
    """Max matches on one menu, counting all crossings in [0,1] and isolated ties.

    Inputs are flat pair gaps and boolean tie choices/teacher preferences. Scores are
    interpolated as reals from the stored endpoints, without evaluating fitted weights.
    """
    require(first.shape == second.shape == tie.shape == truth.shape and first.ndim == 1,
            'shape')
    require(tie.dtype == truth.dtype == bool and np.isfinite(first).all()
            and np.isfinite(second).all(), 'values')
    # Given tie, prediction is gap >= -eps. Otherwise it is gap > eps.
    threshold = np.where(tie, -1.e-12, 1.e-12)
    left = np.where(tie, first >= threshold, first > threshold)
    right = np.where(tie, second >= threshold, second > threshold)
    current = int(np.sum(left == truth))
    changes = {}
    for idx in np.flatnonzero(left != right):
        x = Fraction(float(first[idx]))
        point = (Fraction(float(threshold[idx]))-x)/(Fraction(float(second[idx]))-x)
        require(0 <= point <= 1, 'crossing')
        at = int(tie[idx] == truth[idx])
        delta = changes.setdefault(point, [0, 0])
        delta[0] += at-int(left[idx] == truth[idx])
        delta[1] += int(right[idx] == truth[idx])-at
    maximum = current
    for point in sorted(changes):
        enter, leave = changes[point]
        current += enter
        maximum = max(maximum, current)
        current += leave
        maximum = max(maximum, current)
    require(current == int((right == truth).sum()), 'missed crossing')
    return maximum


def panel(name: str, archive, previous: dict) -> dict:
    rows = json.loads((DATA/f'crossing42_{name}.json').read_bytes())['panels']
    points = np.array([row['points'] for row in rows])
    teacher = gaps(np.array([row['ownership'] for row in rows]), points)
    real = (teacher[:, 0]-teacher[:, 1])/1.e6
    truth = choose(real, points)
    tie = points[:, R] < points[:, L]
    estimates = {}
    for k in ('more', 'more_4101', 'more_4102', 'repeat', 'repeat_4101', 'repeat_4102'):
        a = gaps(archive[f'{name}_{k}_scores'], points)
        estimates[k] = a[:, 0]-a[:, 1]
    draws = np.vstack([np.ones(120), np.random.default_rng(410928).multinomial(
        120, np.full(120, 1./120), 2500)])
    result = {}
    for title, k, j in [('more', 'more_4101', 'more_4102'),
                        ('repeat', 'repeat_4101', 'repeat_4102'), ('mean', 'more', 'repeat')]:
        a, b = estimates[k], estimates[j]
        best = np.array([best_count(x, y, t, z)
                         for x, y, t, z in zip(a, b, tie, truth, strict=True)])
        hits = np.stack([choose(x, points) == truth for x in [a, b]])
        discrete = np.maximum(hits.sum(-1).max(0), (choose((a+b)*.5, points) == truth).sum(1))
        pair = hits.any(0).sum(1)
        require((best >= discrete).all() and (best <= pair).all(), 'nested model classes')
        if title == 'more':
            record = previous[name]['four']['bounds']['three']
            require(record['menu']['right'] == discrete.sum() and record['pair']['right'] == pair.sum(),
                    'stored score mismatch')
        result[title] = dict(right=int(best.sum()), gap_to_target=int(34560-best.sum()),
                             menu_two_plus_mean=int(discrete.sum()), pair=int(pair.sum()),
                             accuracy=interval(draws@best.reshape(-1, 3).sum(1)/truth.size))
    return result


def main() -> None:
    keys = sources()
    previous = json.loads(OUT.read_bytes())
    require(previous['sources'] == keys, 'changed E42 audit')
    with np.load(DATA/'crossing42_scaled.npz', allow_pickle=False) as z:
        result = {name: panel(name, z, previous) for name in ('exam', 'online')}
    print(result)
    result['sources'] = {p.name: sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), OUT]}
    if DEST.exists():
        require(json.loads(DEST.read_bytes()) == result, 'mismatched result')
    else:
        with DEST.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
