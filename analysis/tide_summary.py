"""Matched estimates for E12. Repeated curricula are clustered within each E11 parent."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.tide_online import DATA, PLAN, ROOT, STAGES, digest, course
from mqr.studies.tide_filter import MODES, INDEX

SEEDS = range(13301, 13333)
BOOT = np.random.default_rng(13381).integers(32, size=(10000, 32))
SWITCH = (8, 24, 32, 48, 56)
METRICS = ('paid','cost','qualified','registered','wrong','score','native_ok','online','after2',
           'capped','reached','prior','posterior','step','identified','two','bad_stop')


def interval(a: np.ndarray) -> list[float]:
    if a.shape != (32,) or not np.isfinite(a).all():
        raise ValueError('One observation per independent student required')
    return [float(a.mean()), *np.quantile(a[BOOT].mean(1), [.025, .975]).tolist()]


def reduce_rows(rows: list) -> dict:
    result = {k:float(np.mean([r[k] for r in rows])) for k in METRICS}
    result.update({'native_'+f:float(np.mean([r['scores']['native'][i] for r in rows]))
                   for i, f in enumerate('TPHU')})
    result['all'] = int(all(r['qualified'] for r in rows))
    result['drift'] = max(r['drift'] for r in rows)
    return result


def compare(left: list, right: list) -> dict:
    stats = {m:interval(np.array([a[m]-b[m] for a,b in zip(left,right,strict=True)]))
             for m in left[0]}
    stats['pass'] = bool(stats['paid'][2] < 0 and stats['cost'][2] < 0 and stats['qualified'][1] > -.05)
    return stats


def average(rows: list) -> dict:
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


def summarize(data: dict, cols: list) -> dict:
    seed = data['seed']
    ids, rules, perms = course(seed)
    if (len(set(ids)) != 80 or data['ids'] != ids or data['rules'] != list(map(list, rules))
            or data['changes'] != perms or data['plan'] != digest(PLAN.read_bytes())):
        raise ValueError('Lost a question, condition or plan')
    targets = [int(s*(INDEX[tuple(sorted(4*(i//2)+cols[i % 2] for i in atoms))]+1))
               for *atoms, s in rules]

    def verify(row, t):
        row['identified'] = row['proposal'] == targets[t]
        row['two'] = row['paid'] == 10
        row['bad_stop'] = row['two'] and not row['identified']
        ok = bool(row['code'] and min(row['scores']['forced'][:2]) >= .90)
        if (row['question'] != ids[t] or row['t'] != t or ok != row['qualified']
                or row['cost'] != (row['paid'] if ok else 24)
                or not (10 <= row['paid'] <= 24) or row['drift'] > 1e-8
                or bool(row['reasons']) == bool(row['code'])):
            raise ArithmeticError('Invalid decision')
        if 'trace' in row:
            trace = row['trace']
            if (len(trace) != 12 or sum(len(x['verdict']) for x in trace) != row['paid']
                    or sum(len(x['rows']) for x in trace[8:]) != 8
                    or trace[-1]['code'] != row['proposal'] or trace[-1]['decision']['code'] != row['code']):
                raise ArithmeticError('Incomplete payment path')
    out = dict(seed=seed, modes={}, probes={})
    for mode in MODES:
        stream = data['streams'][mode]
        rows = stream['rows']
        for t,r in enumerate(rows):
            verify(r,t)
        if len(rows) != 64 or stream['paid'] != sum(r['paid'] for r in rows):
            raise ArithmeticError('Incomplete curriculum')
        out['modes'][mode] = dict(total=reduce_rows(rows),
              switch=reduce_rows([rows[t] for t in SWITCH]),
              steady=reduce_rows([r for t,r in enumerate(rows) if t not in SWITCH]),
              stages=[reduce_rows(rows[j:j+8]) for j in range(0,64,8)],
              counts=dict(Counter(reason for r in rows for reason in r['reasons'])),
              paid=stream['paid'], monitor=512, memory=stream['memory'], seconds=stream['seconds'])
    p = data['probes']
    for k,rows in p.items():
        offset = 64 if int(k.split('_')[0]) <= 24 else 72
        if len(rows) != 8:
            raise ValueError('Probe must contain all eight questions')
        for i,r in enumerate(rows):
            verify(r,offset+i)
        out['probes'][k] = reduce_rows(rows)
    for name, a,b in [('pre','8','32'), ('eight','16','40'), ('post','24','48'),
                      ('post_without','24_without','48_without')]:
        out['probes'][name] = reduce_rows(p[a]+p[b])
    out['probe_paid'] = sum(r['paid'] for rows in p.values() for r in rows)
    out['gains'] = {}
    for name,left,right in [('pre',p['8']+p['32'],p['24']+p['48']),
                            ('without',p['24_without']+p['48_without'],p['24']+p['48']),
                            ('own',data['streams']['independent']['rows'],data['streams']['active']['rows'])]:
        if [r['question'] for r in left] != [r['question'] for r in right]:
            raise ValueError('Mismatched exercise')
        v = [(a['n80']-b['n80'])/a['n80'] for a,b in zip(left,right) if a['n80'] and b['n80']]
        out['gains'][name] = [len(v),sum(v)]
    return out


def main() -> None:
    # Obtain public atom order from the already learned E7 queries, without using evaluation labels.
    from experiments.tide_online import inputs, predecessor
    event, forms = inputs()
    students, sources = [], []
    for seed in SEEDS:
        b = (DATA/f'tide_{seed}.json').read_bytes()
        data = json.loads(b)
        parent, _ = predecessor(seed-4000, event)
        base = parent.source.book.base
        cols = []
        for k in (0,2,1,3):
            pos, exact = base.retrieve(forms[0][k])
            if not exact:
                raise ValueError('Missing physical reference')
            cols.append(base.atoms.index(pos))
        if seed != data['seed'] or data['parent'] != digest((DATA/f'stride_{seed-2000}_qwen_40.e11').read_bytes()):
            raise ValueError('Changed student')
        students.append(summarize(data, cols))
        sources.append(digest(b))
    totals, diffs = {}, {}
    for mode in MODES:
        records = [s['modes'][mode] for s in students]
        total = {scope:average([s[scope] for s in records]) for scope in ('total','switch','steady','memory')}
        total['max_drift'] = max(s['total']['drift'] for s in records)
        total['paid'] = sum(s['paid'] for s in records)
        total['mean_seconds'] = float(np.mean([s['seconds'] for s in records]))
        total['stages'] = [average([s['stages'][i] for s in records]) for i in range(8)]
        total['reasons'] = dict(sum((Counter(s['counts']) for s in records), Counter()))
        totals[mode] = total
    for other in MODES:
        a = 'filter' if other == 'static' else 'active'
        if a != other:
            diffs[f'{a}-{other}'] = {key:compare([s['modes'][a][key] for s in students],
                [s['modes'][other][key] for s in students]) for key in ('total','switch','steady')}
    avg = {k:average([s['probes'][k] for s in students]) for k in students[0]['probes']}
    contrasts = {k:compare([s['probes']['post'] for s in students],
                            [s['probes'][k] for s in students]) for k in ('pre','eight','post_without')}
    gains = {}
    for k in students[0]['gains']:
        n, total = np.sum([s['gains'][k] for s in students], axis=0)
        gains[k] = dict(n=int(n), relative=float(total/n) if n else None)
    obj = dict(seeds=list(SEEDS), plan=digest(PLAN.read_bytes()), logs=sources, stages=STAGES, switch=SWITCH,
        totals=totals, differences=diffs, probes=avg, probe_differences=contrasts, conditional=gains,
        paid=sum(t['paid'] for t in totals.values()), probe_paid=sum(s['probe_paid'] for s in students),
        students=students)
    (ROOT/'analysis/results/tide_summary.json').write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False))
    print('Paid',obj['paid'],obj['probe_paid'],gains)
    for name,t in totals.items():
        print(name,t['paid'],round(t['total']['qualified']*2048),round(t['switch']['qualified']*160),
              round(2048*t['total']['native_ok']), t['reasons'])
    for name,d in {**{k:v['total'] for k,v in diffs.items()}, **contrasts}.items():
        print(name,d['pass'],*[np.round(d[k],4).tolist() for k in ('paid','cost','qualified')])


if __name__ == '__main__':
    main()
