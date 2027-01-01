"""Whole-operand-pair exclusion results, stratified by held-out operand pair."""
from __future__ import annotations

from collections import Counter
import json
from statistics import fmean

import numpy as np

if __package__:
    from .factor_summary import OUT, read, package, metric, estimate
else:
    from factor_summary import OUT, read, package, metric, estimate


def summarize(data: list) -> dict:
    arms = [r['mode'] for r in data[0]['results']]
    by_pair = {}
    values = {a:[] for a in arms}
    for i,row in enumerate(data):
        if [r['mode'] for r in row['results']] != arms:
            raise ValueError('Inconsistent grouping')
        idx = tuple(row['results'][0]['sealed'][0]['task'][:2])
        by_pair.setdefault(str(idx), []).append(i)
        for rec in row['results']:
            a = rec['mode']
            seq = rec['lessons']
            if (not all(tuple(x['task'][:2]) == idx for x in rec['sealed']) or
                    any(tuple(x['task'][:2]) == idx for x in seq) or
                    len({tuple(x['task']) for x in seq+rec['sealed']}) != 24):
                raise ValueError('Not a complete operand split')
            m = metric(rec)
            m['pair'] = .5*(m['sealedT']+m['sealedP'])
            m['novel'] = fmean([m['sealed'+f] for f in 'HGV'])
            m['retained_changes'] = sum(any(z['actions'] != r['track'][0]['actions']
                for z in r['track']) for r in seq if r['decision']['action'] in ('add','bind'))
            m['published_floor'] = min(z['ba'] for r in seq
                if r['decision']['action'] in ('add','bind') for z in r['track'])
            values[a].append(m)
    if len(by_pair) != 6 or any(len(group) != 4 for group in by_pair.values()):
        raise ValueError('Incomplete cohort')
    raw = {a:{k:np.asarray([v[k] for v in seq]) for k in seq[0]} for a,seq in values.items()}
    rng = np.random.default_rng(8251)
    ids = np.hstack([rng.choice(group, (10000, len(group))) for group in by_pair.values()])
    stats = {a:{k:float(x.mean()) for k,x in rec.items()} for a,rec in raw.items()}
    paired = {a+'-'+b:{k:estimate(x-raw[b][k], ids) for k,x in raw[a].items()}
              for a,b in [('atoms', x) for x in arms if x != 'atoms']+[('ridge','lexical')]}
    detail = {p:{a:float(raw[a]['pair'][idx].mean()) for a in arms} for p,idx in by_pair.items()}
    return dict(seeds=[s['seed'] for s in data], means=stats, paired=paired, detail=detail,
                actions={a:Counter(x['decision']['action'] for s in data
                                   for x in s['results'][j]['lessons']) for j,a in enumerate(arms)})


if __name__ == '__main__':
    rows = read('pairs', list(range(8201,8225)))
    report = summarize(rows)
    report['sha256'] = package(rows, 'pairs')
    (OUT/'factor_pairs.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    keys = 'pair novel endT held loss retained_changes paid wait'.split()
    print('arm', *keys)
    for a, r in report['means'].items():
        print(a, *(round(r[k], 4) for k in keys))
    print('atoms-pair', report['paired']['atoms-pair']['pair'])
    print('ridge-lexical', report['paired']['ridge-lexical']['pair'])
    for p, info in report['detail'].items():
        print(p, *(round(v, 4) for v in info.values()))
