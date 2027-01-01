"""Readout lifecycle comparison, paired over the 32 source archives."""
from __future__ import annotations

import json

import numpy as np

from analysis.buoy_summary import interval
from experiments.buoy_life import PLAN, ROOT, DATA, SEEDS, digest, EXAMS


def gather() -> tuple:
    records, traces = [], []
    for seed in SEEDS:
        blob = (DATA/f'buoy_life_{seed}.json').read_bytes()
        d = json.loads(blob)
        if (d['seed']!=seed or d['plan']!=digest(PLAN.read_bytes())
                or d['source']!=digest((DATA/f'harbor_{seed}_64.e13').read_bytes())):
            raise ValueError('Broken provenance')
        stats = {}
        for name,v in d['runs'].items():
            a = v['stats']
            seq = v['log']
            if (a['paid']!=sum(r['correct'] is not None for r in seq) or len(seq)!=96
                    or a['paid']+a['wake']!=96 or any(r['paid']!=(r['correct'] is not None) for r in seq)
                    or a['online']!=sum(r['committed'] for r in seq)/3072):
                raise ArithmeticError('Invalid transactions')
            stats[name] = {**a,**{f:v['test'][f]['route'] for f in EXAMS}}
        records.append(stats)
        traces.append(dict(seed=seed,stream=digest(blob),order=d['order'],source=d['source']))
    return records,traces


def main() -> None:
    rows,archives = gather()
    totals,comparisons = {},{}
    for m in rows[0]:
        totals[m] = {f:float(np.mean([s[m][f] for s in rows])) for f in rows[0][m]}
        print(m,*(round(totals[m][k],4) for k in
                        ['paid','online','first','return','route','action','pass','expand','reuse','reject','novel']))
        comparisons[m] = {f:interval([s['grow_write'][f]-s[m][f] for s in rows])
                          for f in ['route','action','paid','online','first','return','expand','pass','novel']}
    for k in ('grow_write','four_write','eight_write','shared_write'):
        d = {f:interval([s[k][f]-s[k]['cut_'+f] for s in rows]) for f in ('route','action','pass','novel')}
        comparisons[k+'-cut'] = d
        print(k,'cut',np.round(d['route'],4),np.round(d['action'],4))
    out = dict(totals=totals,comparisons=comparisons,archives=archives,records=rows,
               plan=digest(PLAN.read_bytes()),paths=32*96*32*len(rows[0]))
    (ROOT/'analysis/results/buoy_life.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()

