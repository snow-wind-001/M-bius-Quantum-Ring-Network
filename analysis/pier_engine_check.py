"""Independent E35 checks. Use a FIFO, a pair-incidence matrix and dense KKT solves."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.pier_engine_dev import Delay, GoBoard, enriched

BASE = Path(__file__).resolve().parent/'results'
OUT = BASE/'pier_engine_check.json'
L,R = np.triu_indices(16,1)
M = np.eye(16)[R]-np.eye(16)[L]
AT = (8,12,16,20,24,32,40,48)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observation(history: list, points: list) -> np.ndarray:
    """Build O/N fields from a plain queue and direct neighborhood averages."""
    b,d = GoBoard(10),Delay(8,fifo=True)
    for p in history:
        b.play(p)
        d.push(p)
    x = enriched(b,d)
    x[:,50:] *= .45
    return np.stack([x[points],np.stack([x[list(b._neighbors(p))].mean(0) for p in points])])


def training(path: list, source: bool) -> tuple:
    values,signs = [],[]
    for g in path:
        for event,t in zip(g['events'],AT,strict=True):
            if not event['buy']:
                continue
            x = observation(g['history'][:t],event['choices'])
            task = g['task']-1
            z = x[task]
            if not source:
                z = np.column_stack((z,2.*(z[:,:14]-x[1-task,:,:14])))
            values.append(z)
            signs.append(np.sign(M@event['ranks']))
    return np.stack(values),np.stack(signs)


def fit(data: tuple, prior: np.ndarray, base: np.ndarray,
        fixed: np.ndarray | None = None) -> tuple:
    x,y = data
    flat = x.reshape(-1,len(prior))
    w = prior.copy()
    last = 0.
    for step in range(16):
        p = .5*(1.-np.tanh(2.*y*((x@w)@M.T)))
        a = (y*p)@M
        v = p*(1.-p)*(y!=0.)
        curvature = (M.T*v[:,None,:])@M
        h = base+flat.T@(curvature@x).reshape(flat.shape)/120.
        if step==15:
            break
        g = base@(w-prior)-flat.T@a.ravel()/480.
        if fixed is None:
            delta = np.linalg.solve(h,g)
        else:
            matrix = np.block([[h,fixed.T],[fixed,np.zeros((len(fixed),len(fixed)))]])
            delta = np.linalg.solve(matrix,np.r_[g,np.zeros(len(fixed))])[:len(w)]
        w -= .45*delta
        last = float(np.linalg.norm(delta))
    return w,h,last


def verify(stream: dict, trial: dict, exams: np.ndarray, label: np.ndarray) -> dict:
    source = training(stream['paths']['common'],True)
    target = training(stream['paths']['main'],False)
    assert len(source[0])==24 and len(target[0])==12
    w,h,source_step = fit(source,np.eye(106)[0],.01*np.eye(106))
    f = source[0][:,1]-source[0][:,0]
    correct = f[(f@w)*source[1][:,0]>0]
    c = correct[np.argsort(abs(correct@w))[:3]]
    assert c.shape==(3,106) and np.linalg.cond(c)<1.e4
    base = .01*np.eye(120)
    base[:106,:106] = h
    u,_,target_step = fit(target,np.r_[w,np.zeros(14)],base,np.column_stack((c,np.zeros((3,14)))))
    old = (w+u[:106])/2
    drift = abs(c@(old-w)).max()
    assert drift<1.e-10
    s,t = [task-1 for task in stream['order']]
    a = exams[:,s]@old
    b = exams[:,t]@u[:106]
    y = b+2.*(exams[:,t,:,:14]-exams[:,s,:,:14])@u[106:]
    masks = [label[:,s]*label[:,t]<0,label[:,s]*label[:,t]>0]
    def right(scores,task):
        v = np.sign(scores@M.T)
        assert np.all(v!=0)
        return (v==label[:,task])&(label[:,task]!=0)
    old_ok = right(a,s)
    yes,no = right(y,t),right(b,t)
    scores = dict(source=float(right(exams[:,s]@w,s).sum()/np.count_nonzero(label[:,s])),
                  retained=float(old_ok.sum()/np.count_nonzero(label[:,s])),
                  end=float(yes.sum()/np.count_nonzero(label[:,t])))
    cut = {'end':float(no.sum()/np.count_nonzero(label[:,t]))}
    for key,mask in zip(['joint','agreement'],masks):
        scores[key] = float((yes&old_ok)[mask].mean())
        cut[key] = float((no&old_ok)[mask].mean())
    for key,val in scores.items():
        assert abs(val-trial[key])<1.e-12
    return dict(drift=float(drift),source_last_step=source_step,target_last_step=target_step,
                unprotected_drift=float(np.max(np.abs(f@(old-w)))),cut=cut,
                cut_flips=float(np.mean((b@M.T>0)!=(y@M.T>0))))


def timing(rows: list) -> dict:
    first,stable = [],[]
    for row in rows:
        curve = row['curve']
        first.append(next((i for i,v in enumerate(curve) if v>=.8),25))
        stable.append(next((i for i in range(len(curve)) if min(curve[i:])>=.8),25))
        assert first[-1]==row['n80'] and stable[-1]==row['stable']
        assert abs(row['worst']-max(row['old_curve'][0]-z for z in row['old_curve']))<1.e-12
    return dict(first=first,stable=stable,first_n=sum(v<25 for v in first),stable_n=sum(v<25 for v in stable),
                learned=sum(v>0 and u<25 for v,u in zip(first,stable)),
                first_with_source=[x+24 if x<25 else None for x in first],
                stable_with_source=[x+24 if x<25 else None for x in stable],
                reached_by=[sum(i<=n for i in first) for n in range(len(curve))],
                stable_by=[sum(i<=n for i in stable) for n in range(len(curve))])


def transfer(a: list, b: list) -> dict:
    valid = [(p,q) for p,q in zip(a,b,strict=True) if p<25 and 0<q<25]
    return dict(eligible=len(valid),both_failed=sum(p==q==25 for p,q in zip(a,b)),
                only_main=sum(p<25 and q==25 for p,q in zip(a,b)),
                only_control=sum(q<25 and p==25 for p,q in zip(a,b)),
                target_only=float(np.mean([1.-p/q for p,q in valid])) if valid else None,
                with_source=float(np.mean([1.-(p+24)/(q+24) for p,q in valid])) if valid else None)


def ledger(streams: dict) -> dict:
    counter = Counter()
    for s in streams.values():
        for mode,path in s['paths'].items():
            n = 0
            for g in path:
                assert g['history'][-2:]==[100,100]
                counter['games'] += 1
                for t,e in zip(AT,g['events'],strict=True):
                    assert e['choices'][e['pick']]==g['history'][t]
                    assert (e['ranks'] is not None)==(g['review'] or e['buy'])
                    if e['buy']:
                        assert len(e['ranks'])==16 and len(set(e['choices']))==16
                        n += 1
                        counter['paid'] += 1
                    else:
                        assert e['step']==0.
                        counter['audit' if g['review'] else 'skipped'] += 1
            assert n==(24 if mode in ('full','earlier','common') else 12)
    assert counter==Counter(games=864,paid=1920,audit=1536,skipped=3456)
    return dict(counter)


def main() -> None:
    archive = BASE/'pier_engine_games.json'
    score = BASE/'pier_engine.json'
    raw = json.loads(archive.read_text())
    data = json.loads(score.read_text())
    assert data['raw']==digest(archive)
    records = ledger(raw['streams'])
    panels = [z for block in raw['tests'].values() for z in block]
    records['exams'] = len(panels)
    records['calls'] = sum(records[k] for k in ('paid','audit','exams'))
    assert records['calls']==4296
    exams = np.stack([observation(z['history'],z['choices']) for z in panels])
    label = np.sign(np.array([z['ranks'][1:] for z in panels])@M.T)
    assert int((label[:,0]*label[:,1]<0).sum())==data['opposite']
    rows = [verify(raw['streams'][str(seed)],data['trials']['main'][i],exams,label)
            for i,seed in enumerate(data['seeds'])]
    times = {k:timing(v) for k,v in data['trials'].items()}
    ratios = {k:{t:transfer(times['main'][t],times[k][t]) for t in ('first','stable')}
              for k in ('cold','matched','full')}
    cut = {k:float(np.mean([r['cut'][k] for r in rows])) for k in ('joint','agreement','end')}
    report = dict(code=digest(Path(__file__)),score=digest(score),raw=digest(archive),ledger=records,
                  estimates=rows,times=times,ratios=ratios,cut=cut)
    payload = json.dumps(report,separators=(',',':'),allow_nan=False)+'\n'
    if OUT.exists():
        assert OUT.read_text()==payload
    else:
        OUT.write_text(payload)
    print(records,cut,ratios)


if __name__=='__main__':
    main()
