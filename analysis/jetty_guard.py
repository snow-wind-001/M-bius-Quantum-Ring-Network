"""Conditional E14 replay. Only paid rows reach the constrained updater."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from analysis.buoy_audit import FEES, TASKS, check, interval
from analysis.buoy_guard import SOURCE, ROOT, base, grade, paid
from mqr.studies.jetty_guard import SkillGuard

PLAN = ROOT/'analysis/jetty_guard_plan.md'
OUT = ROOT/'analysis/results/jetty_guard.json'
# metric, policy, reset history at task boundary, external enrollment timing
METHODS = {
    'main':('conflict','margin',False,False),
    'plain':('none','margin',False,False),
    'reset':('conflict','margin',True,False),
    'equal':('conflict','equal',False,False),
    'plain_equal':('none','equal',False,False),
    'free':('conflict','free',False,False),
    'plain_free':('none','free',False,False),
    'gradient':('gradient','margin',False,False),
    'all':('all','margin',False,False),
    'reverse':('aligned','margin',False,False),
    'clock':('conflict','margin',False,True),
    'clock_plain':('none','margin',False,True),
    'clock_equal':('conflict','equal',False,True),
}
TOTAL = ('updates','attempts','blocked','changed','conflict','clipped','sweeps','enrolled',
         'drifted','wrong','paid','joint','unreached','selected','old_moved','old_initial')
MEAN = ('seconds','bytes','step','cap','slope','fee','passed','online','cosine',
        'forget','final_min','active')


def train(method: str, visible: list, log: list) -> tuple:
    """No examination labels, semantic targets or extra paid rows in either list."""
    metric, policy, reset, replay = METHODS[method]
    learner = SkillGuard(metric,policy,replay=replay)
    snapshots, events, picks, anchors, controls = [], [], [], {}, {}
    seconds, last = 0.,0
    for t, ((q, actions, start), row) in enumerate(zip(visible,log,strict=True)):
        if t%24==0:
            if reset:
                learner.memory.clear()
            snapshots.append(learner.w.copy())
        begin = perf_counter()
        pick, _, k = learner.offer(q,actions,start)
        seconds += perf_counter()-begin
        check(q.indices.tolist()==row['candidates'] and row['row']==k
              and actions[:,k].tolist()==row['seen'],'Mismatch with paid evidence')
        correct = paid(row,pick)
        scheduled = row['anchors']>last
        last = row['anchors']
        begin = perf_counter()
        e = learner.settle(correct,admit=scheduled if replay else None)
        seconds += perf_counter()-begin
        events.append(e)
        picks.append(pick)
        if (t+1)%24 in FEES:
            snapshots.append(learner.w.copy())
        if e['enrolled'] or scheduled:
            top = int(q.indices[(q.features @ learner.w).argmax()])
            if e['enrolled']:
                anchors[t] = dict(top=top,moved=False)
            if scheduled:
                controls[t] = dict(original=row['choice'],initial=top,moved=False)
        for j in anchors.keys() | controls.keys():
            old = visible[j][0]
            top = int(old.indices[(old.features @ learner.w).argmax()])
            if j in anchors:
                anchors[j]['moved'] |= anchors[j]['top']!=top
            if j in controls:
                controls[j]['moved'] |= controls[j]['original']!=top
    sums = {k:sum(e[k] for e in events) for k in
            ('cap','step','slope','changed','blocked','clipped','conflict','enrolled','sweeps')}
    sums.update(anchors=anchors,picks=picks,paid=learner.clock,seconds=seconds,
                bytes=sum(x.nbytes for x in [learner.w,*learner.memory,*learner.anchors])+8*len(learner.values),
                attempts=sum(e['cap']>2.e-10 for e in events),updates=sum(e['step']>1.e-10 for e in events),
                selected=sum(e['active']>0 for e in events),
                active=float(np.mean([e['active'] for e in events])),
                cosine=float(np.mean([e['cosine'] for e in events])),
                drift=max(e['drift'] for e in events),worst=max(e['violation'] for e in events),
                drifted=sum(e['moved'] for e in anchors.values()),
                old_initial=sum(e['initial']!=e['original'] for e in controls.values()),
                old_moved=sum(e['moved'] for e in controls.values()))
    if policy!='free':
        check(sums['drifted']==0,'An admitted winner changed')
    return np.stack(snapshots), sums


def study(seed: int, data: dict, meta: dict) -> dict:
    raw = (base.DATA/f'buoy_{seed}.json').read_bytes()
    check(meta['log']==sha256(raw).hexdigest() and meta['seed']==seed,'Altered stream')
    original = json.loads(raw)
    train_set, exam, source = base.prepare(seed,data)
    check(source['source']==meta['source'] and source['layouts']==meta['layouts'],'Changed ancestry')
    rows = [r for t in TASKS for r in original['stages'][t]['full']['records']]
    visible = [item[:3] for item in train_set]
    log = [{k:r[k] for k in ('row','candidates','seen','choice','correct','anchors')} for r in rows]
    out = dict(seed=seed)
    for method in METHODS:
        weights, s = train(method,visible,log)
        s['wrong'] = sum(rows[t]['target']!=a['top'] for t,a in s['anchors'].items())
        s['online'] = float(np.mean([a[q.indices.tolist().index(p)]==item[5]
                                    for p,item,(q,a,_) in zip(s['picks'],train_set,visible)]))
        grade(exam,weights,s,None)
        s['forget'] = max(s['stages'][t]['forgotten'] for t in 'ABN')
        s['final_min'] = min(s['final'][t][0] for t in TASKS)
        if method=='plain_free':
            check(s['picks']==[r['choice'] for t in TASKS for r in original['stages'][t]['both_off']['records']],
                  'Unprotected reference replay differs')
        out[method] = s
    return out


def summarize(people: list, method: str) -> dict:
    group = [p[method] for p in people]
    totals = {k:sum(r[k] for r in group) for k in TOTAL}
    totals.update({k:float(np.mean([r[k] for r in group])) for k in MEAN})
    totals.update({k:max(r[k] for r in group) for k in ('drift','worst')})
    totals['stages'] = {t:{k:float(np.mean([r['stages'][t][k] for r in group]))
                           if k not in ('unreached','passed')
                           else sum(r['stages'][t][k] for r in group)
                           for k in group[0]['stages'][t]} for t in TASKS}
    totals['final'] = {t:np.mean([r['final'][t] for r in group],axis=0).tolist() for t in base.EXAMS}
    return totals


def contrast(people: list, first: str, second: str) -> dict:
    keys = ('fee','joint','passed','online','step','bytes','unreached','forget','final_min')
    deltas = {k:interval([p[first][k]-p[second][k] for p in people]) for k in keys}
    deltas['support'] = deltas['fee'][2]<0 and min(deltas[k][1] for k in ('joint','passed'))>-.03
    deltas['final_route'] = {t:interval([p[first]['final'][t][0]-p[second]['final'][t][0]
                                         for p in people]) for t in base.EXAMS}
    return deltas


def main() -> None:
    raw = SOURCE.read_bytes()
    data = base.cached()
    people = []
    for seed, meta in zip(base.SEEDS,json.loads(raw)['students'],strict=True):
        people.append(study(seed,data,meta))
        print('checked',seed,flush=True)
    groups = {m:summarize(people,m) for m in METHODS}
    pairs = [('main',m) for m in METHODS if m!='main']+[('clock','clock_plain'),
            ('clock','clock_equal'),('plain','plain_equal'),('free','plain_free')]
    diffs = {a+'-'+b:contrast(people,a,b) for a,b in pairs}
    result = dict(source=sha256(raw).hexdigest(),plan=sha256(PLAN.read_bytes()).hexdigest(),
                  methods=METHODS,groups=groups,deltas=diffs,students=people)
    OUT.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
