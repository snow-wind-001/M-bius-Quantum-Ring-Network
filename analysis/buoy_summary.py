"""E14. Matched whole-learner estimates; every unseen instance stays in denominator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.buoy_online import CHECKS, MODES, PLAN
from experiments.buoy_text import ROOT, DATA, SEEDS, TASKS, EXAMS
from experiments.harbor_online import digest

SAMPLES = np.random.default_rng(19322).integers(32,size=(10000,32))


def interval(values) -> list:
    x = np.asarray(values,float)
    if x.shape!=(32,) or not np.isfinite(x).all():
        raise ValueError('All students required')
    return [float(x.mean()),*np.quantile(x[SAMPLES].mean(1),[.025,.975]).tolist()]


def analyze(d: dict, mode: str) -> dict:
    trace = d['stages']
    scores = d['scores']
    pos = {t:trace[t][mode]['indices'] for t in TASKS}
    seq = [r for t in TASKS for r in trace[t][mode]['records']]
    if len(seq)!=96 or any(type(r['correct'])!=bool or len(r['action'])!=8 for r in seq):
        raise ValueError('Broken sequence')
    for r in seq:
        own = r['seen'][r['candidates'].index(r['choice'])]
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(r['action']),np.uint8))
        if (bits[r['row']]!=int(own>0) or r['seen'].count(own if r['correct'] else -own)!=r['compatible']):
            raise ArithmeticError('Invalid action evaluation')
    result = {}
    for j,t in enumerate(TASKS):
        s = scores[t]
        route = [s['route'][i] for i in pos[t]]
        n = next((k for k,p in zip(CHECKS,route) if p>=.8),None)
        end = pos[t][-1]
        steps = [i for name in TASKS[j+1:] for i in pos[name]]
        result[t] = dict(n80=n,fee=n if n is not None else 25,route=route,
                   action=s['action'][end],four=s['four'][end],passed=route[-1]>=.80,
                   forgotten=0. if not steps or mode in ('fresh','reset_metric') else
                   max(0.,route[-1]-min(s['route'][i] for i in steps)))
    final = pos['U'][-1]
    result.update(online=sum(r['hits'] for r in seq)/3072,
                  identified=sum(r['choice']==r['target'] for r in seq)/96,
                  informative=sum(r['information'] for r in seq),
                  step=sum(r['step'] for r in seq),updates=sum(r['step']>1.e-10 for r in seq),
                  drift=max(r['drift'] for r in seq),anchors=seq[-1]['anchors'],
                  bytes=trace['U'][mode]['bytes'],seconds=sum(trace[t][mode]['seconds'] for t in TASKS),
                  all_pass=all(scores[f]['route'][final]>=.8 for f in TASKS),
                  final={f:{m:scores[f][m][final] for m in ['route','action','four','regret']} for f in EXAMS},
                  fee=float(np.mean([result[t]['fee'] for t in TASKS[1:]])),
                  pass_rate=float(np.mean([result[t]['passed'] for t in TASKS[1:]])))
    return result


def summarize(rows: list) -> dict:
    result = {}
    for t in TASKS:
        levels = np.array([r[t]['route'] for r in rows])
        result[t] = dict(route=levels.mean(0).tolist(),
             reached=(np.maximum.accumulate(levels,axis=1)>=.80).sum(0).tolist(),
             **{k:float(np.mean([r[t][k] for r in rows])) for k in ['fee','action','four','passed','forgotten']})
    result.update({k:float(np.mean([r[k] for r in rows])) for k in
                   ['fee','pass_rate','identified','online','step','updates','anchors','bytes','informative','seconds']})
    result.update(max_drift=max(r['drift'] for r in rows),all_pass=sum(r['all_pass'] for r in rows),
            final={f:{k:float(np.mean([r['final'][f][k] for r in rows])) for k in rows[0]['final'][f]}
                   for f in EXAMS})
    return result


def main() -> None:
    scores,meta = [],[]
    policies = (*MODES,'fresh','reset_metric')
    for seed in SEEDS:
        raw = (DATA/f'buoy_{seed}.json').read_bytes()
        d = json.loads(raw)
        if seed!=d['seed'] or digest(PLAN.read_bytes())!=d['plan']:
            raise ValueError('Run provenance')
        if digest((DATA/f'harbor_{seed}_64.e13').read_bytes())!=d['source']:
            raise ValueError('Archive mismatch')
        r = {k:analyze(d,k) for k in policies}
        for k in ('fresh','reset_metric'):
            if r[k]['A']|{'forgotten':0.} != r['full']['A']|{'forgotten':0.}:
                raise ArithmeticError('First stage changed')
        z = d['scores']
        meta.append(dict(seed=seed,log=digest(raw),**{k:d[k] for k in ('source','paid_before','size','layouts')},
             controls={f:[z[f]['route'][0],z[f]['action'][0],*z[f]['cosine'],z[f]['recall'],z[f]['oracle']]
                       for f in EXAMS}))
        scores.append(r)
    totals = {k:summarize([r[k] for r in scores]) for k in policies}
    diffs = {}
    for k in policies[1:]:
        delta = {a:interval([r['full'][a]-r[k][a] for r in scores])
                 for a in ('fee','pass_rate','online','identified','step','updates','all_pass')}
        delta['pass'] = delta['fee'][2]<0 and delta['pass_rate'][1]>-.03
        diffs[k] = delta
    out = dict(plan=digest(PLAN.read_bytes()),checks=CHECKS,totals=totals,
          comparisons=diffs,prior=sum(r['paid_before'] for r in meta),
          controls={f:np.mean([r['controls'][f] for r in meta],axis=0).tolist() for f in EXAMS},
          control_names=['overlap','overlap_action','cosine','cosine_action','candidate_recall','target_action'],
          students=meta,records=scores)
    (ROOT/'analysis/results/buoy_summary.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
    for m,r in totals.items():
        print(m,*(round(r[t]['fee'],2) for t in TASKS),'post',round(r['fee'],2),round(r['pass_rate'],3),
              'online',round(r['online'],3),'joint',r['all_pass'],*[round(r['final'][t]['route'],3) for t in EXAMS])
    for k,x in diffs.items():
        print(k,*[np.round(x[f],4) for f in ('fee','pass_rate','online')],x['pass'])
    print('controls',out['controls'])


if __name__=='__main__':
    main()

