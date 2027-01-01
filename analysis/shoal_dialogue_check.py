"""Audit the independent seven-view live-dialogue lab and its paired decisions."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from analysis.shoal_verify import student
from experiments.shoal_dialogue import SEEDS, ARMS, OUT, inputs, run, schedule


def evaluate(raw: dict) -> dict:
    assert raw['inputs']==inputs()
    rows = raw['rows']
    assert list(map(int,rows))==list(SEEDS)
    summaries = {m:[] for m in ARMS}
    for seed,r in rows.items():
        tasks,_ = schedule(int(seed))
        for m,value in r.items():
            for item,c in zip(value['ledger'],tasks[8 if m=='late' else 0:],strict=True):
                assert item['target']==list(c.task.lags)
                assert item['kind']==c.kind and item['source']==c.source
            s = student(value)
            s['menus'] = value['cost']['menus']
            s['remixed'] = value['cost'].get('remixed',0)
            summaries[m].append(s)
    means = {m:{k:np.mean([x[k] for x in ts]) for k in ts[0]} for m,ts in summaries.items()}
    contrasts = {}
    for target,base in (('view','base'),('edit','wide'),('edit','view'),('wide','base'),
                        ('edit','cold'),('edit','ridge'),('edit','local'),('edit','table'),
                        ('edit','late')):
        pairs = list(zip(summaries[target],summaries[base],strict=True))
        result = {k:paired([a[k]-b[k] for a,b in pairs]) for k in (
            'all_fee','common_fee','early_paid','late_paid','new_paid','new_first','new_stay',
            'all_online','all_final','new_online','new_final','same_final','change_final',
            'new_A_final','B_final','A_final','exception_paid','regular_paid','bytes','seconds')}
        result['trend'] = paired([(y['late_paid']-x['late_paid'])-(y['early_paid']-x['early_paid'])
                                  for x,y in pairs])
        result['saved'] = sum(int(x['all_fee']<y['all_fee']) for x,y in pairs)
        result['joint'] = sum(int(x['all_fee']<y['all_fee'] and x['new_online']>=y['new_online']
                              and x['new_final']>=y['new_final']) for x,y in pairs)
        contrasts[target+'_minus_'+base] = result
    # Verify complete random-White execution, including activated broad queries.
    for name in ('base','view','wide','edit','table'):
        _,m,z = run((SEEDS[0],name))
        original = rows[str(SEEDS[0])][m]
        for k in ('digest','ledger','blind','cost','memory'):
            assert original[k]==z[k]
    def wins(d,tests):
        return d['all_fee'][2]<0 and all(d[k][1]>=-.01 for k in tests)
    x = contrasts['view_minus_base']
    c = contrasts['edit_minus_cold']
    gate = dict(semantic=x['new_A_final'][1]>0 and x['B_final'][1]>0 and x['all_fee'][2]<=0,
                broad=wins(contrasts['edit_minus_view'],['all_online','all_final']),
                transfer=wins(c,['all_online','all_final']) and c['trend'][1]>0,
                paid_back=contrasts['edit_minus_late']['all_fee'][2]<0,
                ridge=wins(contrasts['edit_minus_ridge'],['new_online','new_final','new_A_final','B_final']))
    return dict(means=means,contrasts=contrasts,checks={k:bool(v) for k,v in gate.items()},
                replay=5*116*48,
                same_table=sum(r['edit']['digest']==r['table']['digest'] for r in rows.values()),
                same_table_blind=sum(r['edit']['blind']==r['table']['blind'] for r in rows.values()))


def main() -> None:
    src = OUT/'shoal_dialogue.json'
    summary = evaluate(json.loads(src.read_text()))
    summary['data'] = sha256(src.read_bytes()).hexdigest()
    (OUT/'shoal_dialogue_check.json').write_text(json.dumps(summary,allow_nan=False,indent=1)+'\n')
    print(summary['checks'])


if __name__=='__main__':
    main()
