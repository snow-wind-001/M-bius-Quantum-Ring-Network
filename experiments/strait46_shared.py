"""Fit small shared maps on E46 purchased responses, without loading the exam."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis.strait46_guard_slack import step, run as storage
from experiments import strait46_run as run
from mqr.studies import strait46_shared as model

OUT = run.env.DATA/'strait46_shared_train.json'
ARMS = tuple(prefix+'_'+mode for prefix in ('id','public') for mode in ('plain','replay','preserve'))


def inputs() -> dict:
    paths = ('analysis/strait46_shared_plan.md','experiments/strait46_shared.py',
             'mqr/studies/strait46_shared.py','analysis/strait46_guard_slack.py',
             'mqr/studies/strait46_guard.py','experiments/strait46_guard.py')
    return {**run.sources(),**run.env.lock(paths)}


def lessons(seed: int, log: dict) -> list:
    """Logged queries are fixed. Extract only the visible words, paid gaps and answers."""
    raw = {**run.old.scores(),**run.words.load()}
    student = run.Student('switch')
    items = []
    for (_,(_,name,word)),game,reported in zip(run.tasks(seed),[r for r in log['games']
                                               if not r['review']],log['lessons'],strict=True):
        student.begin(name,word,np.asarray(raw[word]))
        samples = []
        for e in game['events']:
            if e['buy']:
                i,j = e['ij']
                gap = np.subtract(e['x'][j],e['x'][i])
                student.update(gap,e['bit'])
                samples.append((gap,e['points'][j]<e['points'][i],e['bit'],student.p))
            else:
                assert e['bit'] is None
        np.testing.assert_allclose(student.post,reported['post'],atol=1.e-12,rtol=0.)
        assert 2<=len(samples)==reported['paid']<=4
        student.seal()
        items.append((('青','橙','紫').index(name),int(np.argmax(raw[word])),samples))
    return items


def fit(name: str, items: list, direct: bool) -> tuple:
    keyed,mode = name.split('_')
    learner = model.SharedMap(mode,step,direct)
    trace = np.zeros((109,model.DIM*model.WIDTH))
    metrics = np.zeros((108,len(model.FIELDS)))
    correct = np.zeros(108,bool)
    history,clocks,keys,cost = [],[],[],[]
    original = np.empty((0,model.SIZE))
    n = 0
    for i,(alias,scope,samples) in enumerate(items):
        x = model.key(alias,scope,i+1 if keyed=='id' else None)
        keys.append(x)
        cost.append(len(samples))
        a,m = learner.constraints(original)
        for d,tie,y,target in samples:
            t0 = time.perf_counter_ns()
            gap = d@learner.predict(x)
            correct[n] = int(tie if abs(gap)<=1.e-12 else gap>0)==y
            t1 = time.perf_counter_ns()
            metrics[n] = learner.update(x,target)
            clocks.append((t1-t0,time.perf_counter_ns()-t1))
            if mode=='preserve':
                assert np.all(a@learner.theta>0.) and np.all(a@learner.theta>=.75*m-1.e-9)
            n += 1
            trace[n] = learner.theta
        raw = learner.seal(x,[(2*y-1)*d for d,_,y,_ in samples])
        history.append(raw)
        original = np.stack(history)
        np.testing.assert_array_equal(learner.rows(),model.lattice(original))
    return dict(theta=trace,keys=np.stack(keys),steps=metrics,correct=correct,
                paid=np.array(cost),anchors=original),clocks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    limit = time.monotonic()+parser.parse_args().wait
    keys,source = run.sources(),inputs()
    outputs,timings = {a:[] for a in ARMS},{a:[] for a in ARMS}
    for seed in run.SEEDS:
        path = run.DIR/f'{seed}_switch.json'
        while not path.exists():
            if time.monotonic()>limit:
                raise FileNotFoundError(path)
            time.sleep(5)
        source[str(path)] = storage.digest(path)
        items = lessons(seed,run.load(seed,'switch',keys))
        for name in ARMS:
            values,clocks = fit(name,items,False)
            table,_ = fit(name,items,True)
            for k,v in values.items():
                np.testing.assert_array_equal(v,table[k])
            outputs[name].append(values)
            timings[name].extend(clocks)
        print(seed,flush=True)
    arrays = {a+'_'+k:np.stack([d[k] for d in rows]) for a,rows in outputs.items() for k in rows[0]}
    clocks = {a:np.percentile(c,[50,95],axis=0).tolist() for a,c in timings.items()}
    assert all(source[k]==v for k,v in inputs().items())
    storage.save(OUT,dict(sources=source,fields=list(model.FIELDS),seeds=run.SEEDS),arrays,clocks)


if __name__=='__main__':
    main()
