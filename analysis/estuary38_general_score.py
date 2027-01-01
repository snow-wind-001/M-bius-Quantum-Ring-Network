"""E38C. Stronger field criterion with zero cost calibration. Aggregate actual and fixed histories."""
from __future__ import annotations

import json
import numpy as np

from analysis import estuary38_score as ref
from experiments import estuary38_general as c
from mqr.studies.estuary38_general import Adaptive,SCALE,require

L,R = ref.L,ref.R
env = c.env
OUT = env.DATA/'estuary38_general_score.json'
NPZ = OUT.with_suffix('.npz')
EXTRA = ('same','fixed','free','now','no_field')
ALL = (*c.run.ARMS,*EXTRA)


def replay(seed: int, logs: dict) -> tuple:
    tasks = c.scene.tasks(seed)
    keys = [t[1] for t in tasks]
    traces = {m:ref.Trace(m,keys) for m in ALL}
    for m in EXTRA:
        traces[m].student = Adaptive('solo' if m=='same' else m)

    def record(*args):
        for name in ('bank',*EXTRA):
            traces[name].observe(*args)
    c.rollout(seed,'bank',saved=logs['bank'],observer=record)
    table = ref.Trace('bank',keys)
    c.rollout(seed,'bank',saved=logs['bank'],direct=True,observer=table.observe)
    for a,b in zip(traces['bank'].paths+traces['bank'].book,table.paths+table.book,strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-8,rtol=0.)
    c.rollout(seed,'solo',saved=logs['solo'],observer=traces['solo'].observe)
    return tasks,traces


def assess(mode: str, trace: ref.Trace, tasks: list, exam: tuple, lang: dict) -> dict:
    x,teacher,tie,_ = exam
    first = np.zeros_like(tie)
    hits = np.empty((9,17,ref.judge.N),np.uint16)
    old = np.zeros((9,9,ref.judge.N),np.uint16)
    diag = []
    for i,(target,words,_,coeff) in enumerate(tasks):
        t,j = [lang[word] for word in words]
        q = (0 if mode=='now' else t,j)
        view = x[env.AXES.index(q)]*SCALE
        if mode=='no_field':
            view[:,:,-1] = 0.
        y = teacher[env.AXES.index(target)]
        v = y @ coeff
        truth = np.where(v[:,R]==v[:,L],tie,v[:,R]>v[:,L])
        w = np.array(trace.paths[i]+[r[i] for r in trace.book[i:]])
        a = ref.counts(view,w,truth,first)
        n = len(trace.paths[i])
        hits[i,:n] = a[:n]
        hits[i,n:] = a[n-1]
        old[i:,i] = a[n:]
        require(np.array_equal(hits[i,-1],old[i,i]),'end mismatch')
        pure = y[:,:,:2] @ coeff[:2]
        conflict = truth!=(pure[:,R]>pure[:,L])
        predicted = view @ w[n-1]
        good = truth==(predicted[:,R]-predicted[:,L]>1.e-12)
        require(good.sum()==hits[i,-1].sum(),'direct pair scores')
        diag.append([int(conflict.sum()),int((good&conflict).sum()),int((good&~conflict).sum())])
    return dict(hits=hits,old=old,paid=np.array([len(p)-1 for p in trace.paths]),
                guard=trace.check(),contrast=diag)


def main() -> None:
    lock = c.inputs()
    lang = env.lang.load()
    exam = ref.make_exam(c.scene.load())
    aexam = ref.make_exam()
    require(not exam[-1].intersection(aexam[-1]),'exam historical overlap')
    logs,rows,files = [],[],{}
    for seed in c.scene.SEEDS:
        log = c.run.load(seed,lock,c.DIR)
        tasks,traces = replay(seed,log)
        result = {m:assess(m,traces[m],tasks,exam,lang) for m in ALL}
        require(np.array_equal(result['bank']['hits'][:,0],result['solo']['hits'][:,0]),'same start')
        rows.append(result)
        logs.append(log)
        files[str(seed)] = ref.digest(c.DIR/f'{seed}.json')
        print(seed,flush=True)
    groups = {m:{k:np.stack([r[m][k] for r in rows]) for k in ('hits','old','paid')} for m in ALL}
    stats = ref.summarize(groups)
    stats['gates'] = ref.gates(stats)
    stats['gates']['field'] = (stats['estimate']['no_field']['late']['end'][0]<.8
                               and stats['difference']['no_field']['late']['end'][1]>0.)
    stats['ledger'] = ref.ledger(logs,exam)
    stats['guards'] = {m:{k:sum(r[m]['guard'][k] for r in rows)
                          for k in ('registered','checks','breached')} for m in ALL}
    stats['exam_states'] = len(exam[-1])
    stats['cases'] = files
    stats['exam'] = ref.digest(c.scene.BANK)
    stats['concentration'] = np.mean([[row['confidence'] for row in r['bank']['lessons']]
                                      for r in logs],0).tolist()
    stats['contrast'] = {}
    for m in ALL:
        n,ok,other = np.sum([r[m]['contrast'] for r in rows],axis=(0,1))
        total = len(rows)*9*360*120
        stats['contrast'][m] = dict(count=int(n),total=total,hits=int(ok),
            conditional=float(ok/n),aligned=float(other/(total-n)))
    payload = {f'{m}_{k}':v for m,row in groups.items() for k,v in row.items()}
    if NPZ.exists():
        with np.load(NPZ,allow_pickle=False) as src:
            for k,v in payload.items():
                np.testing.assert_array_equal(src[k],v)
    else:
        with NPZ.open('xb') as f:
            np.savez_compressed(f,**payload)
    stats['arrays'] = ref.digest(NPZ)
    if OUT.exists():
        require(json.loads(OUT.read_bytes())==stats,'non-reproducible')
    else:
        with OUT.open('x') as f:
            json.dump(stats,f,indent=1,allow_nan=False)
    print(stats['gates'])


if __name__=='__main__':
    main()
