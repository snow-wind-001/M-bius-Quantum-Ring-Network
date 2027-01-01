"""Aggregate E8 courses by independently trained student, never by action."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'analysis/results'
SEEDS = list(range(8101, 8133))
NAMES = 'TPHGV'


def read(kind: str = 'main', seeds: list = SEEDS) -> list:
    return [json.loads((ROOT/'.external'/f'factor_{kind}_{s}.json').read_text()) for s in seeds]


def package(rows: list, kind: str = 'main') -> str:
    raw = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
    packed = gzip.compress(raw, compresslevel=7, mtime=0)
    (OUT/f'factor_{kind}.json.gz').write_bytes(packed)
    return hashlib.sha256(packed).hexdigest()


def hit(row: dict, only80: bool = False) -> tuple[int, int]:
    """Count every spent label through the first passing window, right-censor at 44."""
    n = 0
    for j, score in enumerate(row['curve']):
        if j:
            n += row['trace'][j-1]['n']
        if (score['ba'] >= .8 if only80 else score['pass90']):
            return n, j
    return 44, 5


def metric(run: dict) -> dict:
    rows = run['lessons']
    decisions = [z['decision'] for z in rows]
    traces = [t for z in rows for t in z['trace']]
    approved = [d['action'] in ('add', 'bind', 'reuse') for d in decisions]
    old_floor = min(min(r) for r in run['old'])
    old_drop = max(x-y for r in run['old'] for x, y in zip(run['old'][0], r))
    m = dict(paid=sum(d['n'] for d in decisions), total=512+sum(d['n'] for d in decisions),
             old=fmean(run['old_end']), old_floor=old_floor, old_drop=old_drop,
             accepted=sum(approved), fit=sum(d['step'] > 0 for d in decisions),
             step=sum(d['step'] for d in decisions), drift=max(d['drift'] for d in decisions),
             time=run['seconds'], correct=fmean(t['first']/16 for t in traces),
             follow=fmean(t['second']/16 for t in traces), both=fmean(t['both']/16 for t in traces),
             complete=sum(t['done'] for t in traces),
             start=fmean(z['curve'][0]['ba'] for z in rows),
             identify=fmean(z['trace'][0]['ties'] == 1 for z in rows),
             trial=fmean(z['trace'][-1]['hits']/8 for z in rows),
             release=fmean(all(v['pass90'] for v in z['release']) for z in rows),
             wait=fmean(hit(z)[0] for z in rows), n80=fmean(hit(z, True)[0] for z in rows),
             reached=fmean(hit(z)[1] <= 4 for z in rows),
             early_pass_freeze=sum(hit(z)[1] <= 4 and not ok for z, ok in zip(rows, approved)))
    for i in range(5):
        m['cum'+str(i)] = fmean(hit(z)[1] <= i for z in rows)
    for i, f in enumerate(NAMES):
        m['end'+f] = fmean(z['end'][i]['ba'] for z in rows)
        m['pass'+f] = fmean(z['end'][i]['pass90'] for z in rows)
    for i in range(5):
        seq = rows[4*i:4*(i+1)]
        m[f'round{i}_paid'] = fmean(r['decision']['n'] for r in seq)
        m[f'round{i}_wait'] = fmean(hit(r)[0] for r in seq)
        m[f'round{i}_start'] = fmean(r['curve'][0]['pass90'] for r in seq)
        m[f'round{i}_end'] = fmean(r['end'][0]['ba'] for r in seq)
    for k in ('paid','wait','start','end'):
        m['change_'+k] = m['round4_'+k]-m['round0_'+k]
    success = [ok and all(v['pass90'] for v in z['release']+z['end'][:2])
               for ok,z in zip(approved,rows)]
    m['qualified'] = fmean(success)
    if run['mode'] != 'reset':
        m.update({k:v for k,v in run['cost'].items() if k != 'primary'})
        m['loss'] = max(z['track'][0]['ba']-s['ba'] for z in rows for s in z['track'])
        m['protected'] = int(old_floor >= .90 and min(run['old_end']) >= .90 and old_drop <= .05)
        m['held'] = int(m['protected'] and all(success) and m['loss'] <= .05
                        and all(s['pass90'] for z in rows for s in z['track']))
        m['strict'] = int(m['held'] and all(x['pass90'] for z in rows for x in z['end']))
        for i, f in enumerate(NAMES):
            m['sealed'+f] = fmean(z['end'][i]['ba'] for z in run['sealed'])
            m['sealed_pass'+f] = fmean(z['end'][i]['pass90'] for z in run['sealed'])
    return m


def estimate(x: np.ndarray, ids: np.ndarray) -> list:
    return [float(x.mean()), *np.quantile(x[ids].mean(axis=1), [.025,.975]).tolist()]


def summarize(rows: list) -> dict:
    raw = {}
    for index, run in enumerate(rows[0]['results']):
        name = run['mode']
        data = [s['results'][index] for s in rows]
        if not all(x['mode'] == name for x in data):
            raise ValueError('Mismatched arm')
        values = [metric(x) for x in data]
        raw[name] = {k:np.array([v[k] for v in values]) for k in values[0]}
    ids = np.random.default_rng(8151).integers(len(rows), size=(10000,len(rows)))
    means = {a:{k:float(x.mean()) for k,x in rec.items()} for a,rec in raw.items()}
    paired = {a:{k:estimate(raw['factor'][k]-v,ids) for k,v in group.items()
                 if k in raw['factor']} for a,group in raw.items() if a != 'factor'}
    changes = {a:{k:estimate(x,ids) for k,x in rec.items() if k.startswith('change_')}
               for a,rec in raw.items()}
    rules, gates = Counter(), Counter()
    ratios = []
    for row in rows:
        student, reset = [next(r for r in row['results'] if r['mode'] == m)
                          for m in ('factor', 'reset')]
        gates[row['gate']] += 1
        for a,b in zip(student['lessons'],reset['lessons']):
            rules[a['decision']['action']] += 1
            (t,j),(u,k) = hit(a),hit(b)
            if j <= 4 and k <= 4 and u:
                ratios.append(1-t/u)
    return dict(seeds=[s['seed'] for s in rows], means=means, main_minus=paired,
                change=changes, main_actions=rules, gates=gates, defined=len(ratios),
                conditional_transfer=fmean(ratios) if ratios else None,
                base_cost={k:fmean(z['base_cost'][k] for z in rows) for k in rows[0]['base_cost']})


if __name__ == '__main__':
    records = read()
    report = summarize(records)
    report['sha256'] = package(records)
    (OUT/'factor_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for a, group in report['means'].items():
        print(a, {k:round(x,4) for k,x in group.items() if k in
            ('paid','accepted','endT','wait','cum0','cum1','held','both','loss','sealedT')})
