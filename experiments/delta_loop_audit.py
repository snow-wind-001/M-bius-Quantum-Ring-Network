"""Read-only comparisons with E19 and characterizations of the controlled response."""
from __future__ import annotations

import json
import numpy as np

from analysis.sail_summary import paired
from experiments.delta_loop import PLAN, OUT, digest

REPORT = OUT.with_name('delta_loop_audit.json')
PRIOR = OUT.with_name('shore_loop.json')


def metrics(rows: list) -> dict:
    steps = np.array([t['step'] for t in rows])
    read = np.array([t['pick'] for t in rows])
    y = np.array([t['target'] for t in rows])
    hits = np.array([t['hits'] for t in rows])
    gradient = np.array([t['gain_grad'] for t in rows])
    vote = np.array([t['evidence'] for t in rows])
    if np.any(steps[vote==0]!=0):
        raise ArithmeticError('Unpaid information moved a parameter')
    return dict(questions=int(steps.size),moved=int((steps>0).sum()),mean_step=steps.mean(),
                learn_s=sum(r['learn_s'] for r in rows),infer_s=sum(r['infer_s'] for r in rows),
                route_by_stage=(y==read).reshape(4,-1).mean(1).tolist(),
                buy_acc=(hits/32.).mean(),gain_steps=int((gradient>0).sum()),
                max_gain=gradient.max(),route_acc=(y==read).mean())


def main() -> None:
    d = json.loads(OUT.read_text())
    old = json.loads(PRIOR.read_text())
    budget_path = OUT.with_name('delta_loop_budget.json')
    cpu = json.loads(budget_path.read_text())
    if d['meta']['roles']!=cpu['meta']['roles'] or d['meta']['streams']!=cpu['meta']['streams']:
        raise ValueError('Different CPU input sequence')
    cpu_check = dict(
        choices=sum(int(a!=b) for u,v in zip(d['runs']['direct']['rows'],cpu['runs']['full']['rows'])
                    for a,b in zip(u['pick'],v['pick'])),
        endpoints=float(np.max(np.abs(np.subtract(d['meta']['uncontrolled'],cpu['meta']['endpoints'])))),
        test=d['arms']['direct']['new']==cpu['runs']['full']['test'],
        digest=digest(budget_path.read_bytes()))
    if d['plan']!=digest(PLAN.read_bytes()) or d['meta']['streams']!=old['meta']['streams']:
        raise ValueError('Changed plan or inputs')
    details = {}
    for mode,r in d['runs'].items():
        rows = r['rows']
        if len(rows)!=64:
            raise ValueError('Budget')
        if any(a[k]!=b[k] for a,b in zip(old['runs']['adaptive']['rows'],rows)
               for k in ('target','evidence')):
            raise ArithmeticError('The usable evidence changed')
        details[mode] = metrics(rows)
    gap = np.array(d['meta']['uncontrolled'])
    mid = np.array(d['meta']['mid'])
    p = {}
    for k,a in d['arms'].items():
        tests = a['new']['tests']
        p[k] = dict(route=[np.mean(r['route']) for r in tests],
                    changes=[sum((int(s,16)^int(t,16)).bit_count() for s,t in
                                 zip(u['decisions'],v['decisions']))
                             for u,v in zip(tests,d['arms']['live']['new']['tests'])])
    delta = {}
    for k in ('cut','direct','zero','even','hidden_live','hidden_direct'):
        delta[k] = {m:paired(np.subtract(d['arms']['live']['new'][m],d['arms'][k]['new'][m]))
                    for m in ('hit','route','pair')}
    out = dict(inputs=[digest(p.read_bytes()) for p in (PLAN,OUT,PRIOR)],metadata_match=True,
               evidence_match=True,cpu_check=cpu_check,details=details,comparisons=delta,template=p,
               mid_nonlin=float(abs(mid-.6*gap).max()),
               mid_flips=int((mid[::2]*gap[::2]<0).sum()),
               edited_sign_count=int((mid[16:40:2]*gap[16:40:2]<0).sum()))
    REPORT.write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
    print(json.dumps(details))


if __name__=='__main__':
    main()
