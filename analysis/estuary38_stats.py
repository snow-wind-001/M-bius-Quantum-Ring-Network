"""E38. Crossed, paired bootstrap for one-bit feedback and a fixed-size Go exam."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

SEED = 380013
LESSONS, LIMIT, PAIRS = 9, 16, 360
FAIL = LIMIT + 1
STAGES = dict(early=slice(0, 3), middle=slice(3, 6), late=slice(6, 9), all=slice(None))
DETAIL = ('cost', 'start', 'end', 'gain', 'n80', 'stable', 'held', 'worst')


def _validate(data: dict) -> tuple:
    if not {'bank', 'solo'} <= data.keys():
        raise ValueError('Missing bank or solo')
    shape = np.shape(data['bank']['hits'])
    if len(shape) != 4 or shape[1:3] != (LESSONS, FAIL) or min(shape) < 1:
        raise ValueError('Expected [students,9,17,openings]')
    n, t, _, b = shape
    order = np.arange(t)
    top = np.triu_indices(t, 1)
    arms = {}
    for name, record in data.items():
        def count(key, dims, cap):
            x = np.asarray(record[key])
            if (x.shape != dims or x.dtype.kind not in 'iuf' or not np.isfinite(x).all()
                    or np.any(x < 0) or np.any(x > cap) or np.any(x != np.floor(x))):
                raise ValueError(f'{name}.{key} needs integer counts of shape {dims}, 0..{cap}')
            return np.ascontiguousarray(x, dtype=np.float64)

        paid = count('paid', (n, t), LIMIT)
        hits = count('hits', shape, PAIRS)
        old = count('old', (n, t, t, b), PAIRS)
        padded = np.arange(FAIL) >= paid[:, :, None]
        if np.any(padded[..., None] & (hits != hits[:, :, -1:])):
            raise ValueError(f'{name} incorrect post-payment padding')
        if np.any(old[:, top[0], top[1]]) or not np.array_equal(old[:, order, order], hits[:, :, -1]):
            raise ValueError(f'{name} future score or inconsistent old baseline')
        arms[name] = paid, hits, old
    return arms, n, b


def _cells(arm: tuple, weights: np.ndarray) -> dict:
    """Per draw, student, lesson. Pool the three styles before testing any threshold."""
    paid, hits, old = arm
    size, b = weights.shape
    den = PAIRS * b

    def resample(x):
        return (weights @ x.reshape(-1, b).T).reshape(size, *x.shape[:-1])

    h = resample(hits)
    passed = 5 * h >= 4 * den
    n80 = np.where(passed.any(-1), passed.argmax(-1), FAIL)
    stable = ((~passed) * np.arange(1, FAIL + 1)).max(-1)
    past = resample(old)
    floors = np.stack([past[:, :, k:, k].min(-1) for k in range(LESSONS - 1)], axis=-1)
    worst = (h[:, :, :-1, -1] - floors) / den
    start, end = h[..., 0] / den, h[..., -1] / den
    cost = np.broadcast_to(paid, start.shape)
    return dict(cost=cost, zero_paid=cost == 0, start=start, end=end, gain=end - start,
                n80=n80, stable=stable, held=stable < FAIL, reached=n80 < FAIL,
                initial=n80 == 0, learned=(n80 > 0) & (stable < FAIL),
                lost=(n80 == 0) & (stable == FAIL), worst=worst)


def _interval(x: np.ndarray) -> list:
    """Row 0 is the original sample. Empty conditional groups have no estimable mean."""
    if not np.isfinite(x[0]):
        return [None, None, None]
    draws = x[1:][np.isfinite(x[1:])]
    bounds = np.quantile(draws, [.025, .975]).tolist() if len(draws) else [None, None]
    return [float(x[0]), *bounds]


def _stages(channels: dict) -> dict:
    """Each channel ends in 9 lessons or 8 eligible source lessons for worst."""
    out = {stage: {k: x[..., group].mean(-1) for k, x in channels.items()}
           for stage, group in STAGES.items()}
    out['late_minus_early'] = {k: v - out['early'][k] for k, v in out['late'].items()}
    return out


def _summarize(channels: dict) -> dict:
    return {stage: {k: _interval(v) for k, v in row.items()} for stage, row in _stages(channels).items()}


def _observed(cells: dict) -> dict:
    out = {}
    for stage, group in STAGES.items():
        totals = {k: int(cells[k][:, group].sum()) for k in
                  ('cost', 'zero_paid', 'held', 'initial', 'lost', 'learned', 'reached')}
        for k in ('n80', 'stable'):
            totals[k] = [int((cells[k][:, group] <= j).sum()) for j in range(FAIL)]
        out[stage] = dict(totals, count=cells['cost'][:, group].size)
    return out


def _subsets(bank: dict, control: dict, users: np.ndarray, store: dict) -> None:
    """Re-form the joint low-start population in each paired draw. Keep failures in it."""
    low = ~bank['initial'] & ~control['initial']
    slower = bank['stable'] > control['stable']
    for stage, group in STAGES.items():
        weights = users[:, :, None] * low[:, :, group]
        total = weights.sum((1, 2))
        store[stage, 'total'].append(total)
        denominator = np.where(total > 0, total, np.nan)
        for k in ('stable', 'held', 'cost', 'gain'):
            for name, values in (('bank', bank), ('control', control)):
                subtotal = (weights * values[k][:, :, group]).sum((1, 2))
                store[stage, name, k].append(subtotal / denominator)
        rate = (users * slower[:, :, group].mean(-1)).sum(1) / users.shape[1]
        store[stage, 'slower'].append(rate)


def _contrast(bank: dict, control: dict, draws: dict) -> tuple:
    transfer, negative, common = {}, {}, {}
    for stage, group in STAGES.items():
        a, b = (cells['stable'][:, group] for cells in (bank, control))
        both = (a < FAIL) & (b < FAIL)
        valid = both & (b > 0)
        transfer[stage] = dict(eligible=int(valid.sum()), total=a.size,
                               mean=float((1. - a[valid] / b[valid]).mean()) if valid.any() else None)
        negative[stage] = dict(total=a.size, slower=int((a > b).sum()), faster=int((a < b).sum()),
                               tied=int((a == b).sum()), slower_both_held=int(((a > b) & both).sum()),
                               control_only=int(((b < FAIL) & (a == FAIL)).sum()),
                               bank_only=int(((a < FAIL) & (b == FAIL)).sum()),
                               neither=int(((a == FAIL) & (b == FAIL)).sum()),
                               slower_rate=_interval(draws[stage, 'slower']))
        total = draws[stage, 'total']
        low = ~bank['initial'][:, group] & ~control['initial'][:, group]
        row = dict(n=int(total[0]), students=int(low.any(1).sum()),
                   valid_draws=int((total[1:] > 0).sum()), bank={}, control={}, difference={})
        for k in ('stable', 'held', 'cost', 'gain'):
            x, y = draws[stage, 'bank', k], draws[stage, 'control', k]
            row['bank'][k], row['control'][k] = _interval(x), _interval(y)
            row['difference'][k] = _interval(x - y)
        common[stage] = row
    return transfer, negative, common


def _paired(bank: dict, control: dict) -> dict:
    """Original-sample deltas preserve student order. No independent per-student inference."""
    delta = {k: bank[k].astype(float) - control[k] for k in DETAIL}
    stages = {s: {k: v.tolist() for k, v in row.items()} for s, row in _stages(delta).items()}
    lesson = {k: v.tolist() for k, v in delta.items()}
    return dict(lesson=lesson, stage=stages, cumulative=delta['cost'].cumsum(1).tolist())


def summarize(data: dict, draws: int = 2500) -> dict:
    """Report bank minus every control, with shared student and opening bootstrap weights.

    Each arm supplies paid[S,9], hits[S,9,17,B] and old[S,9,9,B] in identical order.
    Each opening pools 360 comparisons. The old axes denote closing time and tested lesson.
    """
    if isinstance(draws, (bool, np.bool_)) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError('Positive integer draws required')
    arms, n, b = _validate(data)
    rng = np.random.default_rng(SEED)

    def resampling(size):
        counts = np.ones((draws + 1, size))
        counts[1:] = rng.multinomial(size, np.full(size, 1. / size), int(draws))
        return counts

    people, boards = resampling(n), resampling(b)
    controls = [name for name in arms if name != 'bank']
    records = {k: defaultdict(list) for k in arms}
    diagnostic = {k: defaultdict(list) for k in controls}
    original = {}
    for offset in range(0, draws + 1, 64):
        part = slice(offset, offset + 64)
        users = people[part]
        for name in ('bank', *controls):
            values = _cells(arms[name], boards[part])
            if offset == 0:
                original[name] = {k: v[0].copy() for k, v in values.items()}
            for key, channel in values.items():
                records[name][key].append((users[:, :, None] * channel).sum(1) / n)
            if name == 'bank':
                bank = values
            else:
                _subsets(bank, values, users, diagnostic[name])

    means = {name: {k: np.concatenate(v) for k, v in row.items()} for name, row in records.items()}
    estimate = {name: _summarize(row) for name, row in means.items()}
    observed = {name: _observed(row) for name, row in original.items()}
    difference, paired, cumulative, by_lesson = {}, {}, {}, {}
    transfer, negative, common = {}, {}, {}
    for name in controls:
        delta = {k: v - means[name][k] for k, v in means['bank'].items()}
        difference[name] = _summarize(delta)
        paired[name] = _paired(original['bank'], original[name])
        cost = original['bank']['cost'] - original[name]['cost']
        cumulative[name] = [_interval(v) for v in (people @ cost.cumsum(1) / n).T]
        by_lesson[name] = {k: [_interval(v) for v in delta[k].T] for k in DETAIL}
        samples = {k: np.concatenate(v) for k, v in diagnostic[name].items()}
        transfer[name], negative[name], common[name] = _contrast(original['bank'], original[name], samples)
    return dict(estimate=estimate, difference=difference, observed=observed, transfer=transfer,
                students=n, openings=b, draws=int(draws), seed=SEED, failure=FAIL,
                cumulative=cumulative, by_lesson=by_lesson, paired=paired,
                negative=negative, common_low=common)
