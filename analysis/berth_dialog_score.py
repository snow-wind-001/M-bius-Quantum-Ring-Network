"""E37 direct-field transfer. Only aggregates may be exported from the runner."""
from __future__ import annotations

from time import perf_counter_ns

import numpy as np

from analysis.cove_dialog_score import interval, flatten
from mqr.studies.berth_dialog import MODES, RESET, WEIGHTS, Student, design


def n80(x: list) -> tuple:
    """First and sustained crossings. Five denotes failure after at most four receipts."""
    good = np.asarray(x) >= .8
    return (int(good.argmax()) if good.any() else 5,
            int(np.logical_and.accumulate(good[::-1])[::-1].argmax()) if good[-1] else 5)


def study(x: np.ndarray, y: np.ndarray, stream: list, mode: str, mirror=None) -> dict:
    """Select before purchase. Exams are read by this evaluator, never by the student."""
    model = Student(mode)
    rows, purchases, times, costs, steps, headers, prior = [], [], [], [], [], [], []
    peak = memory = correct = total = 0
    for stage, (teach, quiz) in enumerate(stream):
        if stage and mode in RESET:
            model = Student(mode)
        if stage and mode in WEIGHTS:
            model.reset_metric()
        bought = []
        scores = [float(np.mean(model.predict(x[quiz]) == y[quiz]))]
        for j, i in enumerate(teach):
            force = mirror[stage][j] if mode in ('weights_same','same') else None
            start = perf_counter_ns()
            prediction, buy = model.decide(x[i],force)
            times.append(perf_counter_ns()-start)
            bought.append(buy)
            total += 1
            correct += int(prediction == y[i])
            peak = max(peak,model.nbytes+memory)
            if not buy:
                continue
            start = perf_counter_ns()
            step = model.pay(int(y[i]))
            costs.append(perf_counter_ns()-start)
            steps.append(step)
            peak = max(peak,model.nbytes+memory)
            scores.append(float(np.mean(model.predict(x[quiz]) == y[quiz])))
            for old, (idx, expected) in enumerate(prior):
                w = headers[old] if mode in RESET else model.w
                outputs = np.where(x[idx]@w>1.e-12,1,-1)
                drop = rows[old]['end'] - np.mean(outputs==y[idx])
                rows[old]['drop'] = max(rows[old]['drop'],float(drop))
                rows[old]['flip'] = max(rows[old]['flip'],float(np.mean(outputs!=expected)))
        model.seal()
        peak = max(peak,model.nbytes+memory)
        first, stable = n80(scores)
        rows.append(dict(paid=sum(bought),start=scores[0],end=scores[-1],first=first,
                         stable=stable,drop=0.,flip=0.,anchors=len(model.constraints)))
        purchases.append(bought)
        prior.append((quiz,model.predict(x[quiz])))
        headers.append(model.w.copy())
        if mode in RESET and stage+1 < len(stream):
            memory += model.w.nbytes
    return dict(rows=rows,purchases=purchases,steps=steps,peak=peak,correct=correct,total=total,
                weights=np.array(headers),decide_ns=times,update_ns=costs)


def summarize(runs: list, draws: np.ndarray) -> tuple:
    paid, starts, ends = [flatten(runs,k) for k in ('paid','start','end')]
    early, late = paid[:,:2].mean(1),paid[:,-2:].mean(1)
    first, stable, old, flips = [flatten(runs,k) for k in ('first','stable','drop','flip')]
    steps = [s for r in runs for s in r['steps']]
    assert len(steps) == paid.sum()
    stats = dict(paid=int(paid.sum()),fee_by_course=paid.mean(0).tolist(),
                 online=[sum(r['correct'] for r in runs),sum(r['total'] for r in runs)],
                 hits=[int(round(6*ends.sum())),int(6*ends.size)],
                 end_by_course=ends.mean(0).tolist(),zero_by_course=starts.mean(0).tolist(),
                 late=interval(100*ends[:,-2:].mean(1),draws),
                 fee_last_vs_first=interval(late-early,draws),
                 old=interval(100*old[:,:3].mean(1),draws),
                 flips=interval(100*flips[:,:3].mean(1),draws),
                 max_old=100*float(old.max()), bytes=max(r['peak'] for r in runs),
                 constrained=sum(s['active']>0 for s in steps),
                 moved=sum(s['step']>1.e-10 for s in steps),
                 mean_step=sum(s['step'] for s in steps)/max(len(steps),1),
                 min_slack=min((s['slack'] for s in steps),default=0.),
                 n80=dict(start=int((starts>=.8).sum()),ever=int((first<5).sum()),
                          final=int((ends>=.8).sum()), gained=int(((starts<.8)&(ends>=.8)).sum()),
                          lost=int(((starts>=.8)&(ends<.8)).sum()),
                          first=[int((first<=i).sum()) for i in range(5)],
                          stable=[int((stable<=i).sum()) for i in range(5)],
                          mean=[float(first.mean()),float(stable.mean())]))
    stats['n80']['new_late'] = int(((starts[:,-2:]<.8)&(ends[:,-2:]>=.8)).sum())
    timing = {}
    for k in ('decide_ns','update_ns'):
        values = [n for r in runs for n in r[k]]
        timing[k] = np.percentile(values,[50,95]).tolist() if values else []
    return stats,timing


def assess(scores: np.ndarray, cues: np.ndarray, short: np.ndarray,
           y: np.ndarray, streams: list) -> dict:
    order = np.concatenate([v for stream in streams for course in stream for v in course])
    if not np.array_equal(np.sort(order),np.arange(len(y))):
        raise ValueError('Incomplete or repeated records')
    draws = np.random.default_rng(3714).integers(len(streams),size=(10000,len(streams)))
    archive, metrics, durations = {},{},{}
    for mode in MODES:
        x = design(scores[:,:3],cues,mode)
        runs = [study(x,y,stream,mode,archive['main'][j]['purchases']
                      if mode in ('weights_same','same') else None)
                for j,stream in enumerate(streams)]
        archive[mode] = runs
        metrics[mode],durations[mode] = summarize(runs,draws)
    main = archive['main']
    spend, hits, zero, stable = [flatten(main,k) for k in ('paid','end','start','stable')]
    direct = archive['direct']
    exact = all(r['purchases'] == d['purchases'] and r['rows'] == d['rows']
                for r,d in zip(main,direct,strict=True))
    error = max(float(np.abs(r['weights']-d['weights']).max()) for r,d in zip(main,direct))
    gaps = {}
    for mode,runs in archive.items():
        fees, ends, starts, n = [flatten(runs,k) for k in ('paid','end','start','stable')]
        cold = (zero<.8)&(starts<.8)
        good = (stable<5)&(n>0)&(n<5)
        gaps[mode] = dict(late=interval(100*(hits-ends)[:,-2:].mean(1),draws),
                          cost=interval((spend-fees)[:,-2:].mean(1),draws),
                          savings=interval((spend-fees).mean(1),draws),
                          both_below=int(cold.sum()),main_new=int((cold&(hits>=.8)).sum()),
                          control_new=int((cold&(ends>=.8)).sum()),
                          transfer=[int(good.sum()),float((1.-stable[good]/n[good]).mean()) if good.any() else None])
    quiz = np.array([[q for _,q in stream] for stream in streams])
    views = dict(agent=scores[:,0],user=scores[:,1],pair=scores[:,2],domain=scores[:,3],
                 average=scores[:,:3].mean(1),agent_words=cues[:,0],user_words=cues[:,1],short=short)
    static = {}
    for name,v in views.items():
        good = np.where(v[quiz]>1.e-12,1,-1)==y[quiz]
        acc = good.mean(-1)
        static[name] = dict(correct=int(good.sum()),total=int(good.size),
                            pass_count=int((acc>=.8).sum()),
                            late=interval(100*acc[:,-2:].mean(1),draws),
                            gap=interval(100*(hits-acc)[:,-2:].mean(1),draws),
                            overall=interval(100*(hits-acc).mean(1),draws))
    limits = dict(falling=metrics['main']['fee_last_vs_first'][2]<0,
                  cheaper=gaps['reset']['cost'][2]<0,
                  level=metrics['main']['late'][0]>=80.,
                  reset=gaps['reset']['late'][1]>=-5.,
                  full=gaps['full']['late'][1]>=-5.,
                  base=static['average']['gap'][1]>=-5.,
                  retention=metrics['main']['old'][2]<=5.)
    return dict(metrics=metrics,contrasts=gaps,static=static,direct_match=exact,
                direct_max=error,timing=durations,gates=limits)
