"""E36. Paired prequential and protected-learning measures from in-memory margins."""
from __future__ import annotations

from time import perf_counter_ns

import numpy as np

from mqr.studies.cove_dialog import Calibrator, features


MODES = ('main','reset','full','reset_full','direct','unprotected','noagent','linear','nocue',
         'same_receipts')


def n80(path: list) -> tuple:
    """Return first and sustained crossings in paid feedback units. Seven means failure."""
    passed = np.asarray(path)>=.8
    first = int(passed.argmax()) if passed.any() else 7
    sustained = int(np.logical_and.accumulate(passed[::-1])[::-1].argmax()) if passed[-1] else 7
    return first,sustained


def run_student(x: np.ndarray, y: np.ndarray, stream: list, mode: str, receipts=None) -> dict:
    """Track one student. Never supply exams or declined judgments to the learner."""
    survey = []
    model = Calibrator(mode)
    stored = []
    latest = []
    logs, purchase = [], []
    steps, qtimes, utimes = [], [], []
    peak, online, saved = 0, 0, 0
    reset = mode in ('reset','reset_full','same_receipts')
    for stage,(training,quiz) in enumerate(stream):
        if set(training)&set(quiz):
            raise ValueError('Overlap')
        if reset:
            model = Calibrator(mode)
        curve = [float((model.predict(x[quiz])==y[quiz]).mean())]
        choices = []
        for j,i in enumerate(training):
            force = receipts[stage][j] if mode=='same_receipts' else None
            t = perf_counter_ns()
            pred,buy = model.decide(x[i],force)
            qtimes.append(perf_counter_ns()-t)
            peak = max(peak,model.payload+saved)
            online += int(pred==y[i])
            choices.append(buy)
            if buy:
                t = perf_counter_ns()
                step = model.update(int(y[i]))
                utimes.append(perf_counter_ns()-t)
                steps.append(step)
                peak = max(peak,model.payload+saved)
                curve.append(float((model.predict(x[quiz])==y[quiz]).mean()))
                for j_old,(exam,predictions) in enumerate(stored):
                    w = latest[j_old] if reset else model.w
                    old = np.where(x[exam]@w>0.,1,-1)
                    drop = float((predictions==y[exam]).mean()-(old==y[exam]).mean())
                    logs[j_old]['worst_drop'] = max(logs[j_old]['worst_drop'],drop)
                    logs[j_old]['worst_flip'] = max(logs[j_old]['worst_flip'],
                                                   float((predictions!=old).mean()))
        purchase.append(choices)
        model.seal()
        peak = max(peak,model.payload+saved)
        first, sustained = n80(curve)
        logs.append(dict(paid=sum(choices), start=curve[0], end=curve[-1],
                         first=first, sustained=sustained, worst_drop=0., worst_flip=0.,
                         path=curve, anchors=len(model.constraints)))
        stored.append((quiz,model.predict(x[quiz])))
        if reset:
            latest.append(model.w.copy())
            saved += model.w.nbytes
        survey.append(model.w.copy())
    return dict(rows=logs,purchases=purchase,steps=steps,weights=np.array(survey),
                qtime=qtimes,utime=utimes,peak=peak,online=online)


def interval(values: np.ndarray, draws: np.ndarray) -> list:
    """Bootstrap complete people, preserving every chronological observation."""
    values = np.asarray(values)
    if values.shape!=(draws.shape[1],):
        raise ValueError('One scalar per person')
    low,high = np.quantile(values[draws].mean(axis=1),[.025,.975])
    return [float(values.mean()),float(low),float(high)]


def flatten(runs: list, field: str) -> np.ndarray:
    return np.array([[row[field] for row in run['rows']] for run in runs])


def aggregate(runs: list, draws: np.ndarray) -> tuple:
    n = len(runs)
    paid = flatten(runs,'paid')
    end = flatten(runs,'end')
    start = flatten(runs,'start')
    old = flatten(runs,'worst_drop')[:,:3]
    flip = flatten(runs,'worst_flip')[:,:3]
    first = flatten(runs,'first')
    sustained = flatten(runs,'sustained')
    steps = [s for r in runs for s in r['steps']]
    stats = dict(students=n, paid_total=int(paid.sum()), paid=paid.mean(0).tolist(),
                 answered=sum(r['online'] for r in runs), opportunities=n*30,
                 exam_total=int((8*end).sum()), exam_correct=(8*end).sum(0).astype(int).tolist(),
                 final=end.mean(0).tolist(),initial=start.mean(0).tolist(),
                 late=interval(100*end[:,-2:].mean(1),draws),
                 spend=interval(paid[:,-2:].mean(1),draws),
                 savings=interval(paid[:,:2].mean(1)-paid[:,-2:].mean(1),draws),
                 old_points=interval(100*old.mean(1),draws),
                 worst_person=float(100*old.max()), flip_points=interval(100*flip.mean(1),draws),
                 n80=dict(initial=int((start>=.8).sum()),ever=int((first<7).sum()),
                          end=int((end>=.8).sum()),new=int(((start<.8)&(end>=.8)).sum()),
                          lost=int(((start>=.8)&(end<.8)).sum()),
                          mean=[float(first.mean()),float(sustained.mean())],
                          first=[int((first<=i).sum()) for i in range(7)],
                          sustained=[int((sustained<=i).sum()) for i in range(7)]),
                 bytes=max(r['peak'] for r in runs),
                 anchors=flatten(runs,'anchors').mean(0).tolist(),
                 constrained=sum(int(s['limited']) for s in steps),
                 accepted=sum(int(s['step']>1e-10) for s in steps),
                 min_slack=min((s['slack'] for s in steps),default=0.),
                 mean_step=sum(s['step'] for s in steps)/max(1,len(steps)))
    timing = {}
    for k in ('qtime','utime'):
        values = [v for r in runs for v in r[k]]
        timing[k] = np.quantile(values,[.5,.95]).tolist() if values else []
    return stats,timing


def assess(clean: np.ndarray, cue: np.ndarray, short: np.ndarray,
           labels: np.ndarray, streams: list) -> dict:
    """The only returned data are summary counts, comparisons, timings and numerical checks."""
    flat = np.concatenate([q for stream in streams for course in stream for q in course])
    if not np.array_equal(np.sort(flat),np.arange(len(labels))):
        raise ValueError('Not a non-overlapping partition')
    draws = np.random.default_rng(3602).integers(len(streams),size=(10000,len(streams)))
    all_runs, metrics, timing, static, differences = {},{},{},{},{}
    for mode in MODES:
        x = features(clean,cue,mode)
        runs = [run_student(x,labels,s,mode,all_runs['main'][i]['purchases']
                            if mode=='same_receipts' else None) for i,s in enumerate(streams)]
        all_runs[mode] = runs
        metrics[mode],timing[mode] = aggregate(runs,draws)
    primary = all_runs['main']
    ends = flatten(primary,'end')
    fees = flatten(primary,'paid')
    for mode,runs in all_runs.items():
        costs = flatten(runs,'paid')
        hits = flatten(runs,'end')
        before = flatten(runs,'start')
        paired = (flatten(primary,'start')<.8)&(before<.8)
        differences[mode] = dict(accuracy=interval(100*(ends-hits)[:,-2:].mean(1),draws),
                                  saved=interval((costs-fees)[:,-2:].mean(1),draws),
                                  common_below=int(paired.sum()),primary_new=int((paired&(ends>=.8)).sum()),
                                  control_new=int((paired&(hits>=.8)).sum()))
    quiz = np.asarray([[q for _,q in s] for s in streams])
    views = dict(agent=clean[:,0],user=clean[:,1],pair=clean[:,2],average=clean.mean(1),
                 cue=cue,short=short)
    for name,v in views.items():
        correct = np.where(v[quiz]>0.,1,-1)==labels[quiz]
        by_course = correct.mean(-1)
        static[name] = dict(hits=int(correct.sum()),count=int(correct.size),
                            final=by_course.mean(0).tolist(),
                            late=interval(100*by_course[:,-2:].mean(1),draws),
                            delta=interval(100*(ends-by_course)[:,-2:].mean(1),draws))
    weights_error = max(float(np.max(np.abs(p['weights']-d['weights'])))
                        for p,d in zip(primary,all_runs['direct']))
    equivalent = all(p['purchases']==d['purchases'] and p['rows']==d['rows']
                     for p,d in zip(primary,all_runs['direct']))
    gates = dict(spend_falls=metrics['main']['savings'][1]>0.,
                 cheaper=differences['reset']['saved'][1]>0.,
                 reset=differences['reset']['accuracy'][1]>=-5.,
                 full=differences['full']['accuracy'][1]>=-5.,
                 initial=static['average']['delta'][1]>=-5.,
                 old=metrics['main']['old_points'][2]<=5.)
    return dict(metrics=metrics,static=static,contrasts=differences,timing=timing,
                direct_error=weights_error,direct_match=equivalent,gates=gates)
