"""E28D. Reconcile signed per-course charges and fixed-order paired endpoints."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.dune_check import span
from experiments.dune_all import ARMS, FILE, SEEDS, WORLD, base, inputs, schedule

OUTPUT = base.OUT / 'dune_all_check.json'
PAIRS = [
    ('forest', 'late'),
    ('exact', 'late_exact'),
    ('forest', 'exact'),
    ('late', 'late_exact'),
    ('forest', 'separate'),
    ('exact', 'separate'),
]


def paired(rows: list[dict]) -> dict:
    """Same 10,000 student draws as analysis.sail_summary.paired, vectorized."""
    keys = list(rows[0])
    a = np.array([[r[k] for k in keys] for r in rows], dtype=float)
    assert np.isfinite(a).all()
    n = len(rows)
    indices = np.random.default_rng(17771).integers(n, size=(10000, n))
    weights = np.array([np.bincount(idx, minlength=n) for idx in indices]) / n
    lo, hi = np.quantile(weights @ a, [0.025, 0.975], axis=0)
    return {k: [float(u), float(l), float(h)] for k, u, l, h in zip(keys, a.mean(0), lo, hi)}


def series(
    data: dict, arm: str, tasks: list, changes: list, connected: set, grid: np.ndarray
) -> dict:
    ledger = data['ledger']
    start = 10 if arm.startswith('late') else 0
    assert [x['i'] for x in ledger] == list(range(start, 91))
    assert data['drift'] < 1.0e-8 and len(data['digest']) == 64
    total, checks, wrong, recheck = 0, 0, 0, 0
    observed, confirmed = set(), set()
    values = []
    for e in ledger:
        i = e['i']
        row = tasks[i]
        assert row.code == e['code'] and row.repeat < i
        assert e['exception'] == (i in changes) and e['repeat'] == (row.repeat >= 0)
        assert e['independent'] == (row.u not in connected)
        assert 0 <= e['hits'] <= 32 and 0 <= e['paid'] <= 32 and len(e['trace']) == 1 + e['paid']
        assert 0 < e['left'] <= 32 and e['proposed'] == e['trace'][0] % 8
        key = frozenset((row.u, row.v))
        if key in confirmed:
            recheck += 1
            wrong += int(e['after'] != row.code or e['trace'][0] != row.code)
        observed.add(key)
        if e['left'] == 1:
            confirmed.add(key)
            wrong += int(e['after'] != row.code or e['trace'][-1] != row.code)
        a, b = span(e['trace'], row.code, grid)
        total += e['paid']
        values.append(
            dict(
                e,
                first=a,
                stable=b,
                end=int(b < 33),
                post=int(grid[row.code, e['after']] >= 0.8),
                original=row.repeat,
                changed=(i if row.repeat < 0 else row.repeat) in changes,
            )
        )
    snaps = data['snapshots']
    assert [r['i'] for r in snaps] == [i for i in range(start, 91) if i % 10 == 9 or i == 90]
    for r in snaps:
        before = [e for e in values if e['i'] <= r['i']]
        assert r['paid'] == sum(e['paid'] for e in before)
        assert r['checks'] == sum(e['left'] == 1 for e in before)
        checks += r['checks']
    original = np.array([t.code for t in tasks[:10]])
    held = np.array([grid[original, r['held']] >= 0.8 for r in snaps])
    stats = dict(
        total=total,
        checks=checks,
        wrong=wrong,
        rechecks=recheck,
        covered=len(observed),
        unique_solved=len(confirmed),
        memory=snaps[-1]['memory'],
        conflict=snaps[-1]['conflict'],
        held=held[-1].mean(),
        held_lost=int(sum(held[0] & ~held.all(0))),
        held_drop=float(held[0].mean() - held.mean(1).min()),
        cal_changes=sum(i < 10 for i in changes),
    )
    fresh = [r for r in values if r['i'] >= 10 and not r['repeat']]
    returns = [r for r in values if r['repeat']]
    segments = dict(
        cal=[r for r in values if r['i'] < 10],
        new=fresh,
        first40=[r for r in fresh if r['i'] < 60],
        extra=[r for r in fresh if r['i'] >= 60],
        returns=returns,
        tree_return=[r for r in returns if r['original'] < 10],
        other_return=[r for r in returns if r['original'] >= 10],
        independent=[r for r in fresh if r['independent']],
        independent_all=[r for r in values if r['independent']],
        shared=[r for r in fresh if not r['independent']],
        exceptions=[r for r in fresh if r['exception']],
        exceptions_all=[r for r in values if r['changed']],
        regular=[r for r in fresh if not r['independent'] and not r['exception']],
    )
    assert len(fresh) == 71 and len(returns) == 10 and len(segments['independent']) == 15
    for name, group in segments.items():
        n = len(group)
        prefix = name + '_'
        stats[prefix + 'n'] = n
        stats[prefix + 'paid'] = sum(e['paid'] for e in group)
        if name == 'cal' and not n:
            continue
        if name == 'other_return' and not n:
            continue
        if name in ('tree_return', 'other_return'):
            continue
        assert n > 0, (arm, name)
        stats.update(
            {
                prefix + k: v
                for k, v in dict(
                    hits=sum(e['hits'] for e in group),
                    actions=sum(e['hits'] for e in group) / (32 * n),
                    end=sum(e['end'] for e in group) / n,
                    post=sum(e['post'] for e in group) / n,
                    unique=sum(e['left'] == 1 for e in group) / n,
                    zero=sum(e['first'] == 0 for e in group) / n,
                    first=sum(e['first'] for e in group) / n,
                    stable=sum(e['stable'] for e in group) / n,
                    failed=sum(1 - e['end'] for e in group),
                    miss=sum(e['first'] == 33 for e in group),
                    active=sum(e['active'] for e in group) / n,
                    misled=sum(e['active'] and e['proposed'] != e['code'] % 8 for e in group),
                    transition=sum(e['end'] and not e['post'] for e in group),
                ).items()
            }
        )
    assert total == sum(
        stats[k + '_paid'] for k in ('cal', 'first40', 'extra', 'tree_return', 'other_return')
    )
    stats['before_extension'] = total - stats['extra_paid']
    stats['omit_return_fees'] = total - stats['returns_paid']
    stats['coverage_gap'] = 81 - len(observed)
    stats['net_new_only'] = stats['cal_paid'] + stats['shared_paid']
    return stats


def compare(a: list, b: list) -> dict:
    deltas = [{k: x[k] - y[k] for k in sorted(x.keys() & y.keys())} for x, y in zip(a, b)]
    d = paired(deltas)
    gates = dict(
        price=d['total'][2] < 0,
        new_actions=d['new_actions'][1] >= -0.02,
        new_end=d['new_end'][1] >= -0.02,
        extra_actions=d['extra_actions'][1] >= -0.02,
        extra_end=d['extra_end'][1] >= -0.02,
        independent=d['independent_all_actions'][1] >= -0.03,
        protected=all(not r['wrong'] for r in a + b),
    )
    v = [int(r['total']) for r in deltas]
    affected = {}
    for label in ('none', 'any', 'one', 'two_plus'):
        idx = [
            i
            for i, x in enumerate(a)
            if {
                'none': x['cal_changes'] == 0,
                'any': x['cal_changes'] > 0,
                'one': x['cal_changes'] == 1,
                'two_plus': x['cal_changes'] >= 2,
            }[label]
        ]
        if idx:
            subset = [
                dict(net=v[i], extra=deltas[i]['extra_paid'], new_actions=deltas[i]['new_actions'])
                for i in idx
            ]
            affected[label] = dict(n=len(idx), stats=paired(subset))
    return dict(
        passed=all(gates.values()),
        gates=gates,
        delta=d,
        net=v,
        affected=affected,
        saved=sum(x < 0 for x in v),
        same=v.count(0),
        more=sum(x > 0 for x in v),
        paired_joint=sum(
            r['total'] < 0
            and all(
                r[k] >= v
                for k, v in [
                    ('new_actions', -0.02),
                    ('new_end', -0.02),
                    ('extra_actions', -0.02),
                    ('extra_end', -0.02),
                    ('independent_all_actions', -0.03),
                ]
            )
            for r in deltas
        ),
    )


def main() -> None:
    data = json.loads(FILE.read_text())
    assert data['inputs'] == inputs() and list(map(int, data['rows'])) == list(SEEDS)
    grid = base.paper(2814000)
    assert np.array_equal(grid, data['scores'])
    report = dict(
        digest=sha256(FILE.read_bytes()).hexdigest(),
        passing=int((grid >= 0.8).sum()),
        seeds=list(SEEDS),
        worlds={},
        games=0,
    )
    for world in WORLD:
        streams = {k: [] for k in ARMS}
        for seed in SEEDS:
            rows, changes, connected = schedule(seed, world)
            assert len(changes) == 4 and len({frozenset([r.u, r.v]) for r in rows}) == 81
            for a in ARMS:
                source = data['rows'][str(seed)][world][a]
                streams[a].append(series(source, a, rows, changes, connected, grid))
                report['games'] += 2 * len(source['ledger'])
        table = {a: paired(rr) for a, rr in streams.items()}
        pairs = {a + '-' + b: compare(streams[a], streams[b]) for a, b in PAIRS}
        by_seed = {
            a: [
                {
                    k: int(r[k])
                    for k in (
                        'total',
                        'cal_paid',
                        'first40_paid',
                        'extra_paid',
                        'tree_return_paid',
                        'other_return_paid',
                        'covered',
                        'unique_solved',
                        'cal_changes',
                        'new_failed',
                        'new_miss',
                        'wrong',
                    )
                }
                for r in rr
            ]
            for a, rr in streams.items()
        }
        report['worlds'][world] = dict(
            arms=table,
            pairs=pairs,
            per_seed=by_seed,
            drift=max(data['rows'][str(i)][world][a]['drift'] for i in SEEDS for a in ARMS),
        )
        for label, pair in pairs.items():
            print(world, label, pair['gates'], pair['delta']['total'])
    encoded = json.dumps(report, separators=(',', ':'), allow_nan=False) + '\n'
    OUTPUT.write_text(encoded)
    print('verified', report['games'], report['passing'])


if __name__ == '__main__':
    main()
