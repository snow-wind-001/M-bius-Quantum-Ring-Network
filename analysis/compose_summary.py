"""Generate E7 paired estimates and package the original per-window receipts."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'analysis/results'
RANGES = {'cross': (7301, 32), 'eight': (7401, 16), 'portable': (7501, 32),
          'reserve': (7701, 32), 'dispersed': (7801, 16)}


def archive(name: str, records: list) -> str:
    payload = json.dumps(records, separators=(',', ':'), allow_nan=False).encode()
    target = OUT/f'compose_{name}.json.gz'
    target.write_bytes(gzip.compress(payload, compresslevel=7, mtime=0))
    return hashlib.sha256(target.read_bytes()).hexdigest()


def paired(seeds: list, groups: int, offset: int) -> np.ndarray:
    rng = np.random.default_rng(offset)
    sets = [np.flatnonzero(np.asarray(seeds) % groups == k) for k in range(groups)]
    return np.hstack([rng.choice(t, (10000, len(t))) for t in sets])


def estimate(delta: np.ndarray, ids: np.ndarray) -> list:
    return [float(delta.mean()), *np.quantile(delta[ids].mean(1), [.025, .975]).tolist()]


def values(row: dict) -> dict:
    lessons = row['lessons']
    subset = [i for i, x in enumerate(lessons) if x['axis'] is not None]
    new = [lessons[i] for i in subset]
    n = 3 if len(subset) == 12 else 2
    def avg(a):
        return float(np.mean(list(a)))
    res = dict(row.get('metrics', {}))
    if row['mode'] == 'reset':
        res.update(primary=sum(t['primary'] for t in new),
                   new=sum(t['paid'] for t in new), end=avg(t['fresh_end'] for t in new),
                   reached=avg(t['hit'] is not None for t in new),
                   wait=avg(128 if t['hit'] is None else t['hit'] for t in new),
                   both=avg(q['both']/16 for t in new for q in t['trace']))
    else:
        res.update(row['cost'])
        res.update(row['metrics'])
        res['seconds'] = row['seconds']
        res['prefix_linear'] = sum(t['decision']['operation']=='linear'
                                   for t in lessons if t['axis'] is None)
        res['published'] = sum(t['decision']['step'] > 1e-10 for t in lessons)
        res['shadow_attempts'] = sum(t['decision']['attempts'] for t in lessons)
    def primary_wait(lesson):
        for j, score in enumerate(lesson['curve']):
            if score >= .8:
                return sum(sum(x != 0 for x in t['bought']) for t in lesson['trace'][:j])
        return 64
    res['primary_wait'] = avg(primary_wait(z) for z in new)
    res['reached_zero'] = avg(z['hit'] == 0 for z in new)
    for period, indices in [('early', subset[:n]), ('late', subset[-n:])]:
        res[period+'_primary_wait'] = avg(primary_wait(lessons[i]) for i in indices)
        for field in ('primary', 'paid'):
            res[period+'_'+field] = avg(lessons[i][field] for i in indices)
        res[period+'_end'] = avg(lessons[i]['fresh_end'] if row['mode']=='reset' else
                                 row['end'][i][0][1] for i in indices)
        res[period+'_wait'] = avg(128 if lessons[i]['hit'] is None else lessons[i]['hit']
                                  for i in indices)
    for k in ('primary', 'paid', 'end', 'wait', 'primary_wait'):
        res['change_'+k] = res['late_'+k]-res['early_'+k]
    return res


def summarize(kind: str, first: int, size: int) -> dict:
    seeds = list(range(first, first+size))
    rows = [json.loads((ROOT/'.external'/f'compose_main_{kind}_{s}.json').read_text()) for s in seeds]
    ids = paired(seeds, 4 if kind == 'eight' else 3, 7366)
    target = kind if kind == 'portable' else 'reserve' if kind in ('reserve', 'dispersed') else 'active'
    raw = {}
    for i, row in enumerate(rows[0]):
        name = row['mode']
        assert all(x[i]['mode']==name and x[i]['seed']==s for x, s in zip(rows, seeds))
        scores = [values(x[i]) for x in rows]
        raw[name] = {k: np.asarray([s[k] for s in scores]) for k in scores[0]}
    stats = {name: {k:float(v.mean()) for k, v in data.items()} for name, data in raw.items()}
    diff = {name: {k:estimate(raw[target][k]-v, ids) for k,v in data.items()
                   if k in raw[target]} for name, data in raw.items() if name != target}
    change = {name: {k:estimate(v, ids) for k,v in data.items() if k.startswith('change_')}
              for name, data in raw.items()}
    extra = {}
    if 'reset' in raw:
        pairs = []
        for all_rows in rows:
            q = {a['mode']:a for a in all_rows}
            for a,b in zip(q[target]['lessons'],q['reset']['lessons']):
                if a['axis'] is None:
                    continue
                if a['hit'] is not None and b['hit'] is not None and b['hit'] > 0:
                    pairs.append(1-a['hit']/b['hit'])
        extra = dict(defined_pairs=len(pairs), conditional_transfer=float(np.mean(pairs)) if pairs else None)
    return dict(digest=archive(kind, rows), seeds=seeds, main=target, means=stats,
                main_minus=diff, late_minus_early=change, **extra)


def alias() -> dict:
    seeds = list(range(7601, 7617))
    rows = [json.loads((ROOT/'.external'/f'compose_alias_{seed}.json').read_text()) for seed in seeds]
    ids = paired(seeds, 3, 7608)
    raw = {name: {k:np.array([r['result'][name][k] for r in rows])
                  for k in ('bound','seen','standard','unseen','joint','paid')}
           for name in rows[0]['result']}
    return dict(digest=archive('alias', rows), seeds=seeds,
                means={name:{k:float(x.mean()) for k,x in v.items()} for name,v in raw.items()},
                separate_minus={name:{k:estimate(raw['separate'][k]-x, ids)
                                      for k,x in v.items()} for name,v in raw.items()})


def main() -> None:
    report = {k:summarize(k, *config) for k,config in RANGES.items()}
    report['alias'] = alias()
    (OUT/'compose_summary.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
    for name in RANGES:
        for arm, metrics in report[name]['means'].items():
            print(name, arm, *(round(metrics.get(k, -1), 4) for k in
                                ('total','primary','follow','first','both','end','old','loss','held',
                                 'fresh','words','tables','freezes','reached','wait')))
    print(report['alias']['means'])


if __name__ == '__main__':
    main()
