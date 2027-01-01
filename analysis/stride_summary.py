"""E11 seed-level matched estimates. Failure costs and paid labels are deliberately distinct."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'.external'
BOOT = np.random.default_rng(11381).integers(32, size=(10000, 32))
FIELDS = ('paid', 'cost', 'qualified', 'score', 'published', 'after2', 'capped', 'reached')


def interval(d: np.ndarray) -> list:
    if d.shape != (32,) or not np.isfinite(d).all():
        raise ValueError('Expected all students, each weighted once')
    return [float(d.mean()), *np.quantile(d[BOOT].mean(1), [.025, .975]).tolist()]


def describe(rows: list) -> dict:
    out = {k: float(np.mean([t[k] for t in rows])) for k in FIELDS}
    out['all'] = int(all(t['qualified'] for t in rows))
    out['failed'] = sum(not t['qualified'] for t in rows)
    return out


def compare(fresh: list, experienced: list) -> dict:
    if [r['pair'] for r in fresh] != [r['pair'] for r in experienced]:
        raise ArithmeticError('Unpaired transfer comparison')
    pairs = [(a['n80'], b['n80']) for a, b in zip(fresh, experienced)]
    gain = [(a-b)/a for a, b in pairs if a and b]
    if not gain:
        return dict(joint=0, total_gain=0.)
    return dict(joint=len(gain), total_gain=float(sum(gain)))


def row(data: dict) -> dict:
    groups = data['groups']
    runs = {x['mode']: x for x in data['runs']}
    if len(runs) != 5 or len(set(data['mapping'])) != 10:
        raise ValueError('Missing arm or vocabulary')
    result = dict(seed=data['seed'], prior=data['base_paid'], main={}, probes={}, gains={})
    for arm, run in runs.items():
        rows = run['lessons']
        if sorted(t['pair'] for t in rows) != list(range(45)):
            raise ValueError('Not a complete stream')
        clean = [t for t in rows if data['rules'][t['pair']][2]]
        null = [t for t in rows if not data['rules'][t['pair']][2]]
        if len(clean) != 40 or len(null) != 5:
            raise ValueError('Wrong mixture')
        counts = Counter(t['action'] for t in rows)
        overview = describe(clean)
        overview.update({k: counts[k] for k in ('freeze', 'expand', 'wake', 'reuse')})
        overview.update(null_paid=sum(t['paid'] for t in null), null_release=sum(t['published'] for t in null),
                        full=int(overview['all'] and not any(t['published'] for t in null)),
                        online=float(np.mean([x['online']/32 for r in clean for x in r['trace']])),
                        max_drift=max(t['trace'][-1]['decision']['drift'] for t in rows),
                        max_step=max(t['trace'][-1]['decision']['step'] for t in rows),
                        mean_step=float(np.mean([t['trace'][-1]['decision']['step'] for t in rows])),
                        actual=run['bill']['paid'], cumulative=data['base_paid']+run['bill']['paid'],
                        protected=run['bill']['protected_bytes'], enrolled=run['bill']['accepted'],
                        seconds=run['bill']['interaction_seconds'])
        result['main'][arm] = dict(total=overview, stages=[
            describe([r for r in clean if r['stage'] == j]) for j in range(5)])
        for mode, matrices in run['probes'].items():
            if any([r['pair'] for r in batch] != groups[4] for batch in matrices):
                raise ValueError('Unexpected probe identity')
            result['probes'][mode] = [describe(batch) for batch in matrices]
            result['gains'][mode] = compare(matrices[0], matrices[-1])
    fp, alt = runs['factor']['probes']['factor'], runs['factor']['probes']['ablated']
    qp = runs['qwen']['probes']['qwen']
    if fp[0] != qp[0] or fp[0] != alt[0]:
        raise ArithmeticError('Different fresh comparison')
    if any([t['path'] for t in phase] != [t['path'] for t in fp[0]] for phase in alt):
        raise ArithmeticError('Reset should erase only the prior, leaving identical candidate paths')
    return result


def summary(items: list) -> dict:
    def aggregate(cols: list) -> dict:
        return {key: float(np.mean([x[key] for x in cols])) for key in cols[0]}

    def differences(a: list, b: list) -> dict:
        return {k: interval(np.array([u[k]-v[k] for u, v in zip(a, b)])) for k in a[0]}

    main, curves, checks, changes, joint = {}, {}, {}, {}, {}
    for arm in items[0]['main']:
        series = [item['main'][arm] for item in items]
        main[arm] = dict(total=aggregate([t['total'] for t in series]),
                         stages=[aggregate([t['stages'][k] for t in series]) for k in range(5)])
        if arm != 'reset':
            changes[arm+'-reset'] = differences([t['total'] for t in series],
                                                [i['main']['reset']['total'] for i in items])
    for arm in ('factor', 'qwen', 'ablated'):
        series = [item['probes'][arm] for item in items]
        curves[arm] = [aggregate([s[j] for s in series]) for j in range(5)]
        count = sum(i['gains'][arm]['joint'] for i in items)
        joint[arm] = dict(n=count, change=sum(i['gains'][arm]['total_gain'] for i in items)/count
                          if count else None)
        for time in (1, 2, 3, 4):
            change = differences([s[time] for s in series], [s[0] for s in series])
            changes[f'{arm}-{8*time}'] = change
            checks[f'{arm}-{8*time}'] = bool(change['paid'][2] < 0 and change['cost'][2] < 0
                                               and change['qualified'][1] > -.05)
    changes['same-snapshot'] = differences([i['probes']['factor'][-1] for i in items],
                                           [i['probes']['ablated'][-1] for i in items])
    return dict(main=main, curves=curves, differences=changes, conditional_transfer=joint,
                criteria=checks, students=items)


def main() -> None:
    sources = [DATA/f'stride_{i}.json' for i in range(11301, 11333)]
    data = [json.loads(p.read_bytes()) for p in sources]
    lock = hashlib.sha256((ROOT/'analysis/stride_plan.md').read_bytes()).hexdigest()
    if any(x['plan'] != lock or x['seed'] != i for i, x in enumerate(data, 11301)):
        raise ValueError('Different plan or seed')
    report = summary([row(t) for t in data])
    report.update(plan=lock, logs=[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources],
                  totals=dict(main=sum(t['bill']['paid'] for x in data for t in x['runs']),
                              probes=sum(t['bill']['probe_labels'] for x in data for t in x['runs'])))
    dest = ROOT/'analysis/results/stride_summary.json'
    dest.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False))
    print(report['totals'], report['criteria'], report['conditional_transfer'])
    for arm, data in report['main'].items():
        print(arm, {k:round(v, 4) for k, v in data['total'].items()})
    for arm, records in report['curves'].items():
        for phase, record in enumerate(records):
            print(arm, 8*phase, {k: round(v, 3) for k, v in record.items()})
    for key in ('factor-32', 'qwen-32', 'same-snapshot'):
        print(key, report['differences'][key])


if __name__ == '__main__':
    main()
