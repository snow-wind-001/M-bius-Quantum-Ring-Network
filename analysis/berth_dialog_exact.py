"""Post-run E37 sensitivity analysis. Preserve locked results, recompute with integers."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.berth_dialog_score import assess, flatten, interval, study, summarize
from analysis.berth_dialog_check import check
from experiments import berth_dialog as protocol
from mqr.studies.berth_dialog import design, words


OUT = protocol.OUT.with_name('berth_dialog_exact.json')


def quantile_band(values: list[int], denom: int) -> dict:
    """Compute both inverse-CDF quantiles of the finite empirical bootstrap exactly.

    Each input counts lost (or gained) items from denom items in one stream.
    Convolve the empirical mass n times using integer arithmetic, including ties.
    """
    n = len(values)
    if denom < 1 or not n:
        raise ValueError('Empty score')
    single = Counter(values)
    pmf = Counter({0:1})
    for _ in range(n):
        new = Counter()
        for x,a in pmf.items():
            for y,b in single.items():
                new[x+y] += a*b
        pmf = new
    if sum(pmf.values()) != n**n:
        raise ArithmeticError('Bootstrap sample count')
    def percentile(p: int) -> int:
        c = 0
        for k,f in sorted(pmf.items()):
            c += f
            if c*40 >= p*n**n:
                return k
        raise ArithmeticError('Percentile')
    numerators = [sum(values),percentile(1),percentile(39)]
    return dict(numerators=numerators, denominator=denom*n,
                pp=[100.*v/(denom*n) for v in numerators], resamples=n**n)


def retention(runs: list, draws: np.ndarray) -> dict:
    """Convert six-question exact deterioration into counts prior to aggregation."""
    old = flatten(runs,'drop')[:,:3] * 6
    if not np.allclose(old,old.round(),atol=1.e-12,rtol=0):
        raise ValueError('Non-integer loss')
    old = old.round().astype(int)
    totals = old.sum(1)
    sample = totals[draws].sum(1)
    bounds = np.quantile(sample,[.025,.975])
    exact = quantile_band(totals.tolist(),18)
    return dict(exact=exact, sampled=bounds.tolist(),
                classes_with_drops=int((old>0).sum()), max_lost=int(old.max()),
                on_boundary=int((sample*20==old.size*6).sum()),
                beyond_boundary=int((sample*20>old.size*6).sum()),
                sampled_pass=bool(bounds[1]*20<=old.size*6),
                exact_pass=exact['numerators'][2]*20<=exact['denominator'])


def posthoc(rows: list, scores: np.ndarray, streams: list, y: np.ndarray) -> dict:
    """Strong cue-only controls on fixed data. No changes to the original model or gate."""
    cues = words(rows)
    x = design(scores[:,:3],cues,'main')
    no_lm = design(np.zeros((len(rows),3)),cues,'main')
    draws = np.random.default_rng(3714).integers(len(streams),size=(10000,len(streams)))
    main = [study(x,y,stream,'main') for stream in streams]
    original = flatten(main,'end')
    results = dict(main=retention(main,draws))
    unprotected = [study(x,y,s,'unprotected') for s in streams]
    results['unprotected'] = retention(unprotected,draws)
    difference = flatten(main,'drop')[:,:3]-flatten(unprotected,'drop')[:,:3]
    results['old_vs_unprotected'] = interval(100*difference.mean(1),draws)
    for key,mode in (('cue_active','main'),('cue_equal',None),('cue_full','full')):
        # No query model. Mirror the main payments without resetting the metric.
        if key == 'cue_equal':
            group = []
            for j,s in enumerate(streams):
                # 'same' also resets between courses. Use a single continuous stream
                # student with externally fixed decisions instead.
                group.append(equal_buy(no_lm,y,s,main[j]['purchases']))
            hits = np.array(group)
            rec = dict(paid=sum(sum(r['paid'] for r in s['rows']) for s in main),
                       hits=int(round(6*hits.sum())))
        else:
            controls = [study(no_lm,y,stream,mode) for stream in streams]
            hits = flatten(controls,'end')
            m,_ = summarize(controls,draws)
            rec = dict(paid=m['paid'],hits=m['hits'][0],old=m['old'],online=m['online'])
        rec.update(late=interval(100*hits[:,-2:].mean(1),draws),
                   overall_gap=interval(100*(original-hits).mean(1),draws),
                   late_gap=interval(100*(original-hits)[:,-2:].mean(1),draws))
        results[key] = rec
    domain = {}
    for j,stream in enumerate(streams):
        for k,(_,q) in enumerate(stream):
            name = rows[q[0]][2]
            rec = domain.setdefault(name,dict(n=0,before=0,after=0,lexical=0,paid=0))
            stage = main[j]['rows'][k]
            rec['n'] += len(q)
            rec['before'] += round(len(q)*stage['start'])
            rec['after'] += round(len(q)*stage['end'])
            rec['lexical'] += int((cues[q,1]==y[q]).sum())
            rec['paid'] += stage['paid']
    results['domain'] = domain
    return results


def equal_buy(x: np.ndarray, y: np.ndarray, stream: list, buys: list) -> list:
    """Repeat policy with the same purchased labels in a cue-only continuous student."""
    from mqr.studies.berth_dialog import Student
    s = Student()
    accuracy = []
    for (support,q),actions in zip(stream,buys,strict=True):
        for i,buy in zip(support,actions,strict=True):
            _,paid = s.decide(x[i],buy)
            if paid:
                s.pay(int(y[i]))
        s.seal()
        accuracy.append(float((s.predict(x[q])==y[q]).mean()))
    return accuracy


def run(verify: bool) -> None:
    """Execute a full locked model replay before any post-hoc aggregate is written."""
    if OUT.exists() and not verify:
        raise FileExistsError(OUT)
    r = json.loads(protocol.OUT.read_bytes())
    check(r)
    rows,y,streams,source = protocol.split(protocol.download())
    protocol.require(source==r['source'],'Source mismatch')
    scores,gpu = protocol.encode(rows)
    for k in ('seconds','peak_bytes'):
        gpu.pop(k)
        r['gpu'].pop(k)
    protocol.require(r['gpu']==gpu,'Model replay mismatch')
    short = np.where([len(r[1].split())<=4 for r in rows],1.,-1.)
    replay = assess(scores,words(rows),short,y,streams)
    for k,v in replay.items():
        if k != 'timing':
            protocol.require(r[k]==v,k+' replay mismatch')
    print('Full E37 replay matched',flush=True)
    results = posthoc(rows,scores,streams,y)
    results.update(input_sha256=sha256(protocol.OUT.read_bytes()).hexdigest(),
                   code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    protocol.require(protocol.inputs()==r['inputs'],'Changed sources')
    if verify:
        protocol.require(json.loads(OUT.read_bytes())==results,'Supplement mismatch')
        print('E37 integer replay matched')
    else:
        with OUT.open('x') as f:
            json.dump(results,f,indent=2,allow_nan=False)
            f.write('\n')
        print(results)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)
