"""Paired statistics for E19 independent learner streams; failures always stay in."""
from __future__ import annotations

import json

import numpy as np

from analysis.sail_summary import paired
from experiments.shore_study import DATA, DOMAINS, SEEDS, OUT, digest, TEXT, PLAN, PROTOCOL

OUTPUT = DATA/'shore_summary.json'
METRICS = ('paid','total','prior','online','start','end','n80','missed','exact','available','identified',
           'old_end','drop','ms','step','peak','cross','phrases','correct_rules','black','memory')


def scalar(v: dict, field: str):
    if field=='phrases':
        return np.mean(v['transfer'])
    if field=='memory':
        return sum(v['bytes'].values())
    if field=='correct_rules':
        return np.mean([len(t['likely'])==2 for t in v['course']])
    if field=='black':
        return np.mean([b>0 for t in v['course'] for b in t['games']])
    return v[field]


def describe(streams: list, key: str, fields: tuple = METRICS) -> dict:
    arms = {name:{} for name in streams[0]}
    if any(s.keys()!=arms.keys() for s in streams):
        raise ValueError('Missing paired student')
    for field in fields:
        for a in arms:
            x = [scalar(s[a],field) for s in streams]
            if all(v is None for v in x):
                continue
            if not np.isfinite(np.asarray(x,float)).all():
                raise ValueError('Bad statistic')
            arms[a][field] = np.asarray(x)
    stats = {a:{k:float(x.mean()) for k,x in values.items()} for a,values in arms.items()}
    diffs = {a:{k:paired(arms[key][k]-x) for k,x in values.items()}
             for a,values in arms.items() if a!=key}
    return dict(mean=stats,difference=diffs)


def main() -> None:
    z = json.loads(OUT.read_text())
    if any(z[k]!=digest(p) for k,p in [('plan',PLAN),('protocol',PROTOCOL),('text',TEXT)]):
        raise ValueError('Study inputs differ')
    if set(z['students'])!={str(s) for s in SEEDS}:
        raise ValueError('Missing trial')
    data = dict(source=digest(OUT))
    games = 0
    for s in z['students'].values():
        games += sum(len(t['games']) for v in s['prefix'].values() for t in v)
        for r in s['forks'].values():
            for a,v in r.items():
                if len(v['exam'])!=17 or v['total']!=v['paid']+v['prior'] or v['paid']!=sum(t['paid'] for t in v['course']):
                    raise ValueError('Ledger failure')
                games += sum(len(t['games']) for t in v['course'])
    data.update(games=games)
    for d in DOMAINS:
        rows = [r['forks'][d] for r in z['students'].values()]
        summary = describe(rows,'compose_4')
        costs = np.array([[r[f'compose_{i}']['paid'] for i in range(5)] for r in rows])
        summary['strict_decrease'] = int((np.diff(costs,axis=1)<0).all(1).sum())
        summary['paid_less'] = int((costs[:,-1]<costs[:,0]).sum())
        summary['tests'] = np.array([r['compose_4']['transfer'] for r in rows]).mean(0).tolist()
        data[d] = summary
    OUTPUT.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
