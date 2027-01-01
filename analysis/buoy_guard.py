"""E14 exploratory replay. Equal payments, original timing or self-selected full-gap anchors."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from analysis.buoy_audit import FEES, TASKS, check, interval
from experiments import buoy_online as base
from mqr.studies.buoy_guard import TopGuard
from mqr.studies.buoy_query import Reader

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'analysis/results/buoy_summary.json'
OUT = ROOT/'analysis/results/buoy_guard.json'
MODES = ('full','all','clock')


def paid(record: dict, index: int) -> bool:
    """Reconstruct the verdict for an alternate action on exactly the one charged row."""
    seen, keys = record['seen'], record['candidates']
    response = seen[keys.index(record['choice'])] * (1 if record['correct'] else -1)
    return bool(response == seen[keys.index(index)])


def train(reader: Reader, items: list, log: list, mode: str, baseline: list) -> tuple:
    """Run one sequence with paid outcomes only. Evaluation data is excluded from items."""
    saved, snapshots, references = {}, [], {}
    total_step = seconds = worst = gap_drift = 0.
    updates = anchor_count = 0
    logkeys = []
    for t, ((q,actions,start), r) in enumerate(zip(items,log,strict=True)):
        if t%24==0:
            snapshots.append(reader.w.copy())
        scheduled = r['anchors']>anchor_count
        anchor_count = r['anchors']
        begin = perf_counter()
        pick, action, k = reader.offer(q,actions,start)
        seconds += perf_counter()-begin
        check(k==r['row'] and actions[:,k].tolist()==r['seen']
              and q.indices.tolist()==r['candidates'], 'Mismatched purchased row')
        verdict = paid(r,pick)
        begin = perf_counter()
        effect = (reader.settle(verdict,admit=scheduled) if mode=='clock'
                  else reader.settle(verdict))
        seconds += perf_counter()-begin
        enroll = effect.get('enrolled', scheduled)
        if mode=='full':
            check(pick==r['choice'] and all(effect[f]==r[f] for f in effect), 'Baseline record mismatch')
        if (t+1)%24 in FEES:
            snapshots.append(reader.w.copy())
        worst = max(worst,effect['drift'])
        total_step += effect['step']
        updates += int(effect['step']>1.e-10)
        logkeys.append(pick)
        # No labels are read for the following comparison. The comparison never affects training.
        if enroll:
            z = q.features @ reader.w
            saved[t] = dict(top=int(q.indices[z.argmax()]),pre=pick,changed=False,when=None,
                            initial=z-z.max(),raw=len(q.indices)-1)
        if scheduled:
            top = int(q.indices[(q.features @ reader.w).argmax()])
            reference = top if mode=='full' else baseline[t]['top']
            references[t] = dict(registered=bool(enroll),reference=reference,at_write=top,ever=False)
        for j in saved.keys() | references.keys():
            old = items[j][0]
            z = old.features @ reader.w
            top = int(old.indices[z.argmax()])
            if j in saved:
                entry = saved[j]
                if top!=entry['top'] and not entry['changed']:
                    entry['changed'],entry['when'] = True,t+1
                gap_drift = max(gap_drift,float(np.abs(
                    z-z[old.indices.tolist().index(entry['top'])]-entry['initial']).max()))
                entry['final'] = top
            if j in references:
                ref = references[j]
                ref['ever'] |= top!=ref['reference']
                ref['final'] = top
    if mode!='full':
        check(gap_drift<1.e-8 and not any(e['changed'] for e in saved.values()),
              'An admitted complete ranking moved')
    for entry in saved.values():
        del entry['initial']
    stats = dict(n=len(saved),wrong=sum(log[t]['target']!=e['top'] for t,e in saved.items()),
                 changed=sum(e['changed'] for e in saved.values()),
                 changed_final=sum(e['final']!=e['top'] for e in saved.values()),
                 rows=len(reader.anchors),asked_rows=sum(e['raw'] if mode!='full' else 1 for e in saved.values()),
                 before_different=sum(e['pre']!=e['top'] for e in saved.values()),
                 pre_changes=sum(p!=r['choice'] for p,r in zip(logkeys,log)),
                 updates=updates,step=total_step,drift=worst,gap=gap_drift,
                 bytes=sum(v.nbytes for v in [reader.w,*reader.memory,*reader.anchors])+8*len(reader.values),
                 seconds=seconds,paid=reader.clock,seen=logkeys,events=saved,
                 references=references,missing=sum(not e['registered'] for e in references.values()),
                 different=sum(e['at_write']!=e['reference'] for e in references.values()),
                 lost=sum(e['final']!=e['reference'] for e in references.values()))
    return np.stack(snapshots),stats


def grade(exam: dict, weights: np.ndarray, stats: dict, original: dict | None) -> None:
    """Grade the sequence after all training. Reuse the original evaluator, verify every full score."""
    panels = {f:base.evaluate(items,weights) for f, items in exam.items()}
    n = len(FEES)
    if original is not None:
        positions = [k for t in TASKS for k in original['stages'][t]['full']['indices']]
        for f, score in panels.items():
            for key in ('route','action','four','regret'):
                check(score[key]==[original['scores'][f][key][i] for i in positions], 'Panel mismatch')
    scores = {}
    for i,f in enumerate(TASKS):
        route = panels[f]['route']
        levels = route[i*n:(i+1)*n]
        fee = next((k for k,x in zip(FEES,levels) if x>=.80),25)
        scores[f] = dict(fee=fee,unreached=int(fee==25),passed=int(levels[-1]>=.8),
                         end=levels[-1],forgotten=levels[-1]-min(route[(i+1)*n-1:]))
    stats.update(stages=scores, final={f:[s['route'][-1],s['action'][-1],s['four'][-1]]
                                      for f,s in panels.items()},
                 joint=int(all(panels[f]['route'][-1]>=.80 for f in TASKS)))
    for k in ('fee','unreached','passed'):
        stats[k] = sum(scores[t][k] for t in 'BNU')/(1 if k=='unreached' else 3)


def study(seed: int, cache: dict, metadata: dict) -> dict:
    blob = (base.DATA/f'buoy_{seed}.json').read_bytes()
    check(metadata['log']==sha256(blob).hexdigest() and seed==metadata['seed'],'Changed log')
    d = json.loads(blob)
    items, exam, source = base.prepare(seed,cache)
    check(source['source']==metadata['source'] and source['layouts']==metadata['layouts'],'Parent mismatch')
    log = [r for f in TASKS for r in d['stages'][f]['full']['records']]
    visible = [r[:3] for r in items]
    results = {}
    for mode in MODES:
        reader = Reader() if mode=='full' else TopGuard(mode=='clock')
        weights, stats = train(reader,visible,log,mode,results.get('full',{}).get('events',{}))
        # The actual unpurchased labels are used exclusively for retrospective grading.
        stats['online'] = float(np.mean([a[q.indices.tolist().index(p)]==row[5]
                                         for p,row,(q,a,_) in zip(stats['seen'],items,visible)]))
        grade(exam,weights,stats,d if mode=='full' else None)
        results[mode] = stats
    return dict(seed=seed,**results)


def summarize(people: list, mode: str) -> dict:
    rows = [p[mode] for p in people]
    out = {k:sum(r[k] for r in rows) for k in (
        'n','wrong','changed','changed_final','rows','asked_rows','before_different','pre_changes',
        'updates','paid','missing','different','lost','unreached','joint')}
    out.update({k:float(np.mean([r[k] for r in rows])) for k in
                ('bytes','seconds','step','fee','passed','online')})
    out.update({k:max(r[k] for r in rows) for k in ('gap','drift')})
    out['stages'] = {t:{k:float(np.mean([r['stages'][t][k] for r in rows])) if k not in ('unreached','passed')
                        else sum(r['stages'][t][k] for r in rows)
                        for k in rows[0]['stages'][t]} for t in TASKS}
    out['final'] = {f:np.mean([r['final'][f] for r in rows],axis=0).tolist() for f in rows[0]['final']}
    return out


def diagnostics(people: list) -> dict:
    """Audit-only reference identities, selection clocks and paired held-out results."""
    result = {}
    for mode in MODES:
        added, removed, wrong, drift = [], [], [], []
        for p in people:
            seed = p['seed']
            log = json.loads((base.DATA/f'buoy_{seed}.json').read_bytes())
            paid_rows = [r for t in TASKS for r in log['stages'][t]['full']['records']]
            selected = p[mode]['events']
            original = p['full']['events']
            added.extend([seed,int(i)+1] for i in sorted(selected.keys()-original.keys(),key=int))
            removed.extend([seed,int(i)+1] for i in sorted(original.keys()-selected.keys(),key=int))
            for i,entry in selected.items():
                target = paid_rows[int(i)]['target']
                if entry['top']!=target:
                    wrong.append([seed,int(i)+1,entry['top'],target])
            drift.extend([seed,int(i)+1] for i,ref in p[mode]['references'].items() if ref['ever'])
        result[mode] = dict(added=added,removed=removed,semantic_errors=wrong,
                            changed_on_original=drift,final_route_minus_full={
            f:interval([p[mode]['final'][f][0]-p['full']['final'][f][0] for p in people])
            for f in base.EXAMS})
    return result


def main() -> None:
    raw = SOURCE.read_bytes()
    cache = base.cached()
    people = []
    for seed, meta in zip(range(15301,15333),json.loads(raw)['students'],strict=True):
        people.append(study(seed,cache,meta))
        print('checked',seed,flush=True)
    groups = {mode:summarize(people,mode) for mode in MODES}
    deltas = {mode:{k:interval([p[mode][k]-p['full'][k] for p in people])
                    for k in ('fee','passed','joint','online','step','bytes','unreached')}
              for mode in MODES[1:]}
    affected = [dict(seed=p['seed'],window=t+1,full=event,**{
        mode:p[mode]['references'][t] for mode in MODES[1:]})
        for p in people for t,event in p['full']['events'].items() if event['changed']]
    result = dict(source=sha256(raw).hexdigest(),groups=groups,deltas=deltas,
                  affected=affected,students=people,diagnostics=diagnostics(people))
    OUT.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
