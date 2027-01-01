"""Offline E39 audit of real and replayed aggregates. No learner or scoring imports."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parent / 'results/sound39_score.npz'
GROUPS = dict(early=slice(0, 3), middle=slice(3, 6), late=slice(6, 9), all=slice(None))
COUNT_KEYS = ('cost', 'zero_paid', 'held', 'initial', 'lost', 'learned', 'reached')
DETAIL = ('cost', 'start', 'end', 'gain', 'n80', 'stable', 'held', 'worst')
SOURCES = dict(same='bank', static='bank', map_only='bank', free='bank',
               now='bank', no_field='bank', cross='solo')


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def same(actual, expected, key: str) -> None:
    if expected is None:
        check(actual is None, key)
    else:
        np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=0., err_msg=key)


def reconstruct(arm: dict) -> dict:
    """Enumerate actual paid prefixes, including an untrained zero and any failed cases."""
    paid, hits, old = (np.asarray(arm[k]) for k in ('paid', 'hits', 'old'))
    n, t, p, b = hits.shape
    check(t == 9 and p == 17 and n > 0 and b > 0 and paid.shape == (n, t)
          and old.shape == (n, t, t, b), 'count dimensions')
    for x, cap in ((paid, 16), (hits, 360), (old, 360)):
        check(x.dtype.kind in 'iuf' and np.isfinite(x).all() and np.all(x == np.floor(x))
              and np.min(x) >= 0 and np.max(x) <= cap, 'invalid counts')
    first = np.full((n, t), 17)
    stable = np.full((n, t), 17)
    worst = np.empty((n, 8))
    correct, recall = hits.sum(-1, dtype=np.int64), old.sum(-1, dtype=np.int64)
    for i, row in enumerate(paid):
        for j, amount in enumerate(row):
            k = int(amount)
            check(np.all(hits[i, j, k:] == hits[i, j, k]), 'invalid forward filling')
            check(np.all(old[i, j, j] == hits[i, j, k]) and not old[i, :j, j].any(),
                  'future or mismatched old score')
            reached = [int(h) >= 288 * b for h in correct[i, j, :k + 1]]
            for step, ok in enumerate(reached):
                if ok:
                    first[i, j] = min(first[i, j], step)
                    if all(reached[step:]):
                        stable[i, j] = step
                        break
            if j < 8:
                drop = max(0, int(correct[i, j, k]) - min(recall[i, j + 1:, j]))
                worst[i, j] = drop / (360 * b)
    start, end = correct[..., 0] / (360 * b), correct[..., -1] / (360 * b)
    return dict(cost=paid.astype(int), zero_paid=paid == 0, start=start, end=end,
                gain=end - start, n80=first, stable=stable, held=stable <= 16,
                reached=first <= 16, initial=first == 0, learned=(first > 0) & (stable <= 16),
                lost=(first == 0) & (stable == 17), worst=worst)


def stages(cells: dict) -> dict:
    """Compute one average per student per stage before any paired comparisons."""
    out = {s: {k: v[:, g].mean(1) for k, v in cells.items()} for s, g in GROUPS.items()}
    out['late_minus_early'] = {k: v - out['early'][k] for k, v in out['late'].items()}
    return out


def observed(cells: dict, expected: dict) -> None:
    for s, g in GROUPS.items():
        row = expected[s]
        check(row['count'] == cells['cost'][:, g].size, 'number of courses')
        for k in COUNT_KEYS:
            same(row[k], int(cells[k][:, g].sum()), f'{s}.{k}')
        for k in ('n80', 'stable'):
            bins = np.bincount(cells[k][:, g].ravel(), minlength=18)
            same(row[k], bins.cumsum()[:17], f'{s}.{k} curve')
            check(bins[17] == row['count'] - row[k][-1], f'{s}.{k} failures')


def subsets(stats: dict, name: str, bank: dict, control: dict) -> None:
    for s, g in GROUPS.items():
        a, b = (x['stable'][:, g] for x in (bank, control))
        ok = (a <= 16) & (b <= 16)
        eligible = ok & (b > 0)
        transfer = stats['transfer'][name][s]
        check(transfer['total'] == a.size and transfer['eligible'] == eligible.sum(), 'transfer support')
        same(transfer['mean'], ((b[eligible] - a[eligible]) / b[eligible]).mean()
             if eligible.any() else None, f'{name}.{s}.transfer')
        negative = stats['negative'][name][s]
        check(negative['total'] == a.size, 'negative transfer support')
        for k, mask in dict(slower=a > b, faster=a < b, tied=a == b, slower_both_held=(a > b) & ok,
                            bank_only=(a <= 16) & (b == 17), control_only=(a == 17) & (b <= 16),
                            neither=(a == 17) & (b == 17)).items():
            same(negative[k], mask.sum(), f'{name}.{s}.{k}')
        same(negative['slower_rate'][0], (a > b).mean(), 'slower rate')
        selected = (bank['start'][:, g] < .8) & (control['start'][:, g] < .8)
        group = stats['common_low'][name][s]
        check(group['n'] == selected.sum() and group['students'] == selected.any(1).sum()
              and 0 <= group['valid_draws'] <= stats['draws'], 'conditional support')
        for k in ('stable', 'held', 'cost', 'gain'):
            x, y = (v[k][:, g][selected].astype(float) for v in (bank, control))
            for arm, z in (('bank', x), ('control', y), ('difference', x - y)):
                same(group[arm][k][0], z.mean() if z.size else None, f'{name}.{s}.{arm}.{k}')


def verify_gates(stats: dict) -> None:
    """Threshold arithmetic on reported endpoints only. Interval simulation is separate."""
    diff = stats['difference']['solo']
    low = stats['common_low']['solo']['late']
    late = diff['late']
    rules = dict(cost=late['cost'][-1] < 0, trend=diff['late_minus_early']['cost'][-1] < 0,
                 total=stats['cumulative']['solo'][8][-1] < 0, accuracy=late['end'][1] > -.01,
                 held=late['held'][1] >= -.05 - 1.e-12, old=diff['all']['worst'][-1] < .005,
                 gain=stats['estimate']['bank']['late']['gain'][1] > 0, speed=late['stable'][-1] < 0,
                 joint=low['n'] > 0 and low['valid_draws'] > 0 and low['difference']['stable'][-1] < 0)
    for k, passed in rules.items():
        check(stats['gates'][k] == passed, f'gate {k}')
    if 'field' in stats['gates']:
        check(stats['gates']['field'] == (stats['estimate']['no_field']['late']['end'][0] < .8 and
              stats['difference']['no_field']['late']['end'][1] > 0), 'auxiliary field check')


def reciprocal(stats: dict, averages: dict) -> int:
    """Audit the separate learner-by-evidence comparison at matched payments."""
    checked = 0
    if 'reciprocal' in stats:
        for s in GROUPS:
            for k in ('end', 'stable'):
                values = {m: averages[m][s][k].mean() for m in ('bank', 'same', 'cross', 'solo')}
                on_bank = values['bank'] - values['same']
                on_solo = values['cross'] - values['solo']
                total = values['bank'] - values['solo']
                learner = .5 * (on_bank + on_solo)
                values.update(total=total, learner=learner, trajectory=total - learner,
                              on_bank=on_bank, on_solo=on_solo, interaction=on_bank - on_solo)
                for label, point in values.items():
                    same(stats['reciprocal'][s][k][label][0], point, f'reciprocal {s}.{k}.{label}')
                    checked += 1
    return checked


def auxiliary(source, data: dict, stats: dict) -> None:
    """Reconcile per-student protection and coordinate-conflict counts with their totals."""
    reference = None
    for name, arm in data.items():
        if 'guards' in stats:
            guard = source[f'{name}_guard']
            registered, checks, broken = guard.T
            limit = arm['paid'] @ np.arange(9)
            check(np.all(guard >= 0) and np.all(registered <= 9) and np.all(broken <= checks)
                  and np.all(checks <= limit) and np.all(checks[registered == 9] == limit[registered == 9]),
                  f'{name} guard counts')
            same(guard.sum(0), [stats['guards'][name][k] for k in ('registered', 'checks', 'breached')],
                 f'{name} guards')
        if 'conflict' in stats:
            pairs, good = np.moveaxis(source[f'{name}_conflict'], -1, 0)
            if reference is None:
                reference = pairs
            check(np.array_equal(pairs, reference), 'different teacher comparisons')
            successes = arm['hits'][:, :, -1].sum(-1, dtype=np.int64)
            total = 360 * stats['openings']
            check(np.all(good >= 0) and np.all(good <= pairs) and np.all(good <= successes)
                  and np.all(successes - good <= total - pairs), f'{name} conflict counts')
            expected = stats['conflict'][name]
            same(pairs.sum(), expected['count'], f'{name} conflicting pairs')
            same(good.sum(), expected['hits'], f'{name} conflict hits')
            same(good.sum() / pairs.sum(), expected['accuracy'], f'{name} conflict accuracy')


def receipts(data: dict) -> dict:
    """Official E39 arms share a cold tie rule. Replay counts must match the source lesson."""
    reference = np.asarray(data['bank']['hits'])[:, :, 0]
    for name in ('bank', 'base', 'field', 'risk', 'solo', *SOURCES):
        if name in data:
            check(np.array_equal(data[name]['hits'][:, :, 0], reference), f'{name} initial exam')
    matched = {}
    for replay, source in SOURCES.items():
        if replay in data:
            check(np.array_equal(data[replay]['paid'], data[source]['paid']), f'{replay} source bill')
            matched[replay] = source
    return matched


def verify(data: dict, stats: dict) -> dict:
    """Check all point estimates with the original counts. Do not regenerate bootstraps."""
    check(set(stats['estimate']) == set(data) and stats['failure'] == 17, 'inconsistent arms')
    cells = {m: reconstruct(row) for m, row in data.items()}
    averages = {m: stages(row) for m, row in cells.items()}
    totals = {}
    for m, row in cells.items():
        check(row['cost'].shape[0] == stats['students'] and
              np.shape(data[m]['hits'])[-1] == stats['openings'], 'student or opening count')
        observed(row, stats['observed'][m])
        paid = int(row['cost'].sum())
        totals[m] = dict(paid=paid, first_failed=int((row['n80'] == 17).sum()),
                         stable_failed=int((row['stable'] == 17).sum()))
        if m in stats.get('ledger', {}):
            bill = stats['ledger'][m]['paid']
            same(bill[-1] if isinstance(bill, (tuple, list)) else bill, paid, f'{m}.ledger')
        for s, values in averages[m].items():
            for k, v in values.items():
                same(stats['estimate'][m][s][k][0], v.mean(), f'{m}.{s}.{k}')
                if m == 'bank':
                    continue
                delta = averages['bank'][s][k] - v
                same(stats['difference'][m][s][k][0], delta.mean(), f'{m}.{s}.{k} delta')
                if k in DETAIL:
                    same(stats['paired'][m]['stage'][s][k], delta, f'{m}.{s}.{k} per student')
        if m == 'bank':
            continue
        subsets(stats, m, cells['bank'], row)
        for k in DETAIL:
            delta = cells['bank'][k].astype(float) - row[k]
            same(stats['paired'][m]['lesson'][k], delta, f'{m}.{k} per lesson')
            same(np.asarray(stats['by_lesson'][m][k])[:, 0], delta.mean(0), f'{m}.{k} lesson mean')
        bill = (cells['bank']['cost'] - row['cost']).cumsum(1)
        same(stats['paired'][m]['cumulative'], bill, f'{m}.cumulative')
        same(np.asarray(stats['cumulative'][m])[:, 0], bill.mean(0), f'{m}.mean cumulative')

    checked = 0
    factorial = all(k in data for k in ('base','field','risk','bank'))
    check(factorial == ('factorial' in stats), 'incomplete factorial')
    for s, values in (averages['bank'].items() if factorial else ()):
        for k in (*values, 'total'):
            def point(m):
                if k == 'total':
                    return averages[m][s]['cost'].mean() * (9 if s == 'all' else 3)
                return averages[m][s][k].mean()
            base, field, risk, both = map(point, ('base', 'field', 'risk', 'bank'))
            f0, f1, r0, r1 = field - base, both - risk, risk - base, both - field
            effects = dict(field=(f0 + f1) / 2, risk=(r0 + r1) / 2, interaction=f1 - f0,
                           field_given_base=f0, field_given_risk=f1,
                           risk_given_base=r0, risk_given_field=r1)
            for effect, v in effects.items():
                same(stats['factorial'][effect][s][k][0], v, f'{effect}.{s}.{k}')
                checked += 1
    verify_gates(stats)
    return dict(students=stats['students'], openings=stats['openings'], totals=totals,
                factorial_checks=checked, reciprocal_checks=reciprocal(stats, averages), gate_checks=9)


def audit(path: Path = DEFAULT) -> dict:
    """Read a score NPZ and the adjacent JSON. Only return a report on success."""
    path = Path(path)
    companion = path.with_suffix('.json')
    stats = json.loads(companion.read_bytes())
    digest = sha256(path.read_bytes()).hexdigest()
    if 'arrays' in stats:
        check(stats['arrays'] == digest, 'array digest')
    with np.load(path, allow_pickle=False) as src:
        names = [k[:-5] for k in src.files if k.endswith('_paid')]
        data = {m: {k: src[f'{m}_{k}'] for k in ('paid', 'hits', 'old')} for m in names}
        auxiliary(src, data, stats)
    return dict(verify(data, stats), matched_bills=receipts(data), arrays=digest,
                summary=sha256(companion.read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, allow_nan=False))
