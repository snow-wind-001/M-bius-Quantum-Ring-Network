"""E37 paired bootstrap over students and the shared bank of three-style openings."""
from __future__ import annotations

import numpy as np

SEED = 370013
LESSONS = 9
LIMIT = 12
FAIL = LIMIT + 1
STAGES = dict(early=slice(0, 3), middle=slice(3, 6), late=slice(6, 9), all=slice(None))


def _counts(raw, shape: tuple, upper: int, field: str) -> np.ndarray:
    x = np.asarray(raw)
    if (x.shape != shape or x.dtype.kind not in 'iuf' or not np.isfinite(x).all()
            or (x < 0).any() or (x > upper).any() or (x != np.floor(x)).any()):
        raise ValueError(f'{field} requires nonnegative integer counts of shape {shape}')
    return x.astype(np.float64, copy=False)


def _validate(data: dict) -> tuple:
    if not {'keep', 'reset', 'fresh'} <= data.keys():
        raise ValueError('Missing primary arm or control')
    shape = np.shape(data['keep']['den'])
    if len(shape) != 3 or shape[1] != LESSONS or min(shape) < 1:
        raise ValueError('Expected strict counts [students,9,openings]')
    n, t, b = shape
    denom = _counts(data['keep']['den'], shape, 360, 'den')
    if (denom == 0).any():
        raise ValueError('Each three-style opening must contain strict exam pairs')
    before, future = np.triu_indices(t, 1)
    arms = {}
    for name, row in data.items():
        if not np.array_equal(denom, row['den']):
            raise ValueError('Arms must share exactly the same exam denominators')
        paid = _counts(row['paid'], (n, t), LIMIT, 'paid')
        hits = _counts(row['hits'], (n, t, FAIL, b), 360, 'hits')
        old = _counts(row['old'], (n, t, t, b), 360, 'old')
        if (hits > denom[:, :, None, :]).any() or (old > denom[:, None]).any():
            raise ValueError('Hits exceed strict exam pairs')
        padded = np.arange(FAIL) >= paid[:, :, None]
        if np.any(padded[..., None] & (hits != hits[:, :, -1:, :])):
            raise ValueError('Final paid score must be repeated through card 12')
        if np.any(old[:, before, future]):
            raise ValueError('Old exam before lesson completion')
        if not np.array_equal(old[:, np.arange(t), np.arange(t)], hits[:, :, -1]):
            raise ValueError('Inconsistent terminal and old baseline scores')
        arms[name] = (paid, hits, old)
    return denom, arms


def _resample(x: np.ndarray, draws: np.ndarray) -> np.ndarray:
    # Contract only the opening dimension, keeping all dependent observations together.
    y = draws @ x.reshape(-1, x.shape[-1]).T
    return y.reshape((len(draws), *x.shape[:-1]))


def _scores(arm: tuple, strict: np.ndarray, openings: np.ndarray) -> dict:
    """Compute per-cell statistics [draw, student, lesson] for one block of draws."""
    paid, hits, old = arm
    counts = _resample(hits, openings)
    past = _resample(old, openings)
    start = counts[..., 0] / strict
    end = counts[..., -1] / strict
    passed = 5 * counts >= 4 * strict[..., None]
    n80 = np.where(passed.any(-1), passed.argmax(-1), FAIL)
    # The last miss at card k implies sustained attainment no earlier than k+1.
    stable = np.max((~passed) * np.arange(1, FAIL+1), axis=-1)
    # Test k is first measured at its own close. Do not include the unobserved future.
    floors = np.stack([past[..., k:, k].min(-1) for k in range(LESSONS-1)], axis=-1)
    worst = end[..., :-1] - floors / strict[..., :-1]
    cost = np.broadcast_to(paid, end.shape)
    return dict(cost=cost, zero_paid=cost == 0, start=start, end=end, gain=end-start,
                n80=n80, stable=stable, held=stable < FAIL, reached=n80 < FAIL,
                initial=n80 == 0, learned=(n80 > 0) & (stable < FAIL),
                lost=(n80 == 0) & (stable == FAIL), worst=worst)


def _interval(x: np.ndarray) -> list:
    """Row zero is the actual sample. Exclude it from percentile endpoints."""
    return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]


def _summary(values: dict, reference: dict | None = None) -> dict:
    result = {}
    for stage, row in values.items():
        result[stage] = {
            key: _interval(x if reference is None else x-reference[stage][key])
            for key, x in row.items()
        }
    return result


def _gates(keep: dict, diff: dict) -> dict:
    """Strict endpoints except the inclusive five-point held-rate floor."""
    late = diff['late']
    # Treat roundoff at an exact threshold as equality, never as strict improvement.
    eps = 1.e-12
    tests = dict(cost=late['cost'][2] < -eps, trend=diff['late_minus_early']['cost'][2] < -eps,
                 end=late['end'][1] > -.01 + eps, worst=diff['all']['worst'][2] < .005 - eps,
                 gain=keep['late']['gain'][1] > eps, stable=late['stable'][2] < -eps,
                 held=late['held'][1] >= -.05 - eps)
    tests['economy'] = all(tests[k] for k in ('cost', 'trend', 'end', 'worst'))
    tests['speed'] = tests['stable'] and tests['held']
    return dict(**tests, strict=all(tests.values()))


def _observed(original: dict) -> tuple:
    """Unweighted actual-sample counts, including failures and zero-card passes."""
    counts, transfer = {}, {}
    for name, cells in original.items():
        counts[name] = {}
        if name != 'keep':
            transfer[name] = {}
        for stage, courses in STAGES.items():
            stable = cells['stable'][:, courses]
            row = {k: int(cells[k][:, courses].sum()) for k in
                   ('cost', 'zero_paid', 'held', 'initial', 'lost', 'learned', 'reached')}
            for k in ('n80', 'stable'):
                times = cells[k][:, courses]
                row[k] = [int((times <= j).sum()) for j in range(FAIL)]
            counts[name][stage] = dict(row, count=stable.size)
            if name != 'keep':
                kept = original['keep']['stable'][:, courses]
                valid = (stable > 0) & (stable < FAIL) & (kept < FAIL)
                ratios = 1. - kept[valid] / stable[valid]
                transfer[name][stage] = dict(eligible=ratios.size, total=stable.size,
                                             mean=float(ratios.mean()) if ratios.size else None)
    return counts, transfer


def summarize(data: dict, draws: int = 2500) -> dict:
    """Paired 95% intervals. Every contrast is keep minus the named control.

    For S students, T=9 ordered lessons, B openings, supply paid[S,T], den[S,T,B],
    hits[S,T,13,B] (card zero to 12, forward-filled), old[S,T,T,B] (finish, task).
    Every opening count pools its three styles. Same openings for all methods and times.
    """
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError('A positive integer draw count is required')
    den, arms = _validate(data)
    n, _, b = den.shape
    rng = np.random.default_rng(SEED)

    def weights(size: int) -> np.ndarray:
        w = np.ones((draws + 1, size))
        w[1:] = rng.multinomial(size, np.full(size, 1./size), draws)
        return w

    users = weights(n) / n
    boards = weights(b)
    profiles = {name: {stage: {} for stage in STAGES} for name in arms}
    original = {}
    for offset in range(0, draws+1, 64):
        part = slice(offset, offset + 64)
        strict = _resample(den, boards[part])
        if (strict == 0).any():
            raise ValueError('Exam draw has no strict pairs')
        for name, arm in arms.items():
            cells = _scores(arm, strict, boards[part])
            if offset == 0:
                original[name] = {k: v[0].copy() for k, v in cells.items()}
            for stage, courses in STAGES.items():
                group = profiles[name][stage]
                for key, x in cells.items():
                    if key not in group:
                        group[key] = np.empty(draws + 1)
                    group[key][part] = (users[part] * x[..., courses].mean(-1)).sum(1)
    for row in profiles.values():
        row['late_minus_early'] = {k: late-row['early'][k] for k, late in row['late'].items()}
    estimates = {k: _summary(v) for k, v in profiles.items()}
    differences = {k: _summary(profiles['keep'], v) for k, v in profiles.items() if k != 'keep'}
    counts, transfer = _observed(original)
    gates = {k: _gates(estimates['keep'], v) for k, v in differences.items()}
    return dict(estimate=estimates, difference=differences, students=n, openings=b, draws=int(draws),
                seed=SEED, failure=FAIL, gates=gates, observed=counts, transfer=transfer)
