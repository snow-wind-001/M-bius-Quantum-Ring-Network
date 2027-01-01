"""E39. Portable route predictions and aggregate costs from a locked instruction stream."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
from time import perf_counter

import numpy as np

from experiments.berth_text import CUES, FILE, load as previous
from experiments.sound39_text_data import ROOT, LOCK, CACHE, ROUTES, REPORT, TYPES, corpus, parts
from experiments.sound39_text_encode import load, sources
from mqr.studies.sound39_text import MODES, Reader, chosen_clause, design, lexical


def files() -> dict:
    paths = [Path(__file__),CACHE,ROOT/'mqr/studies/sound39_text.py']
    return {**sources(),**{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}}


def fit(train: list,test: list,scores: dict,mode: str,mirror=None) -> tuple:
    """Only training labels associated with requested views can alter the learner."""
    began = perf_counter()
    students = [Reader(mode),Reader(mode)]
    old = json.loads(FILE.read_bytes())['scores']
    old_x,old_y = [],[]
    for axis in range(2):
        old_x.append(np.array([design((w,w,w),np.tile(old[w],(3,1)),axis,mode)
                               for group in CUES[axis] for w in group]))
        old_y.append(np.repeat(np.arange(3),4))

    def recall():
        return np.array([(x@m.w).argmax(1) for x,m in zip(old_x,students)])

    def matrix(w: str):
        words = parts(w)
        vectors = np.array([scores[v] for v in words])
        return np.array([design(words,vectors[:,i],i,mode) for i in (0,1)])

    baseline = recall()
    x = np.array([[matrix(w) for w in g] for g in test])
    def exam():
        return np.stack([(x[:,:,i]@m.w).argmax(2) for i,m in enumerate(students)],2)
    curve = [exam()]
    changes = []
    purchased = []
    old_hits = [int((baseline==old_y).sum())]
    old_changes = [0]
    pre = []
    payload = 0
    bank = {}
    times = []
    for j,group in enumerate(train):
        receipts = []
        for k,(w,label) in enumerate(group):
            start = perf_counter()
            inputs = matrix(w)
            decisions = [m.decide(inputs[i],None if mirror is None else mirror[j][k][i])
                         for i,m in enumerate(students)]
            paid = [buy for _,buy in decisions]
            pre.append([p==y for (p,_),y in zip(decisions,label)])
            receipts.append(paid)
            payload = max(payload,sum(m.payload for m in students))
            elapsed = perf_counter()-start
            for i,m in enumerate(students):
                if paid[i]:
                    start = perf_counter()
                    changes.append(m.pay(label[i]))
                    bank[w,i] = label[i]
                    elapsed += perf_counter()-start
                    payload = max(payload,sum(r.payload for r in students))
                    previous_answers = recall()
                    old_hits.append(int((previous_answers==old_y).sum()))
                    old_changes.append(int((previous_answers!=baseline).sum()))
            times.append(1.e6*elapsed)
        for m in students:
            m.seal()
        payload = max(payload,sum(m.payload for m in students))
        purchased.append(receipts)
        curve.append(exam())
    stats = dict(paid=int(np.sum(purchased)),by_round=np.sum(purchased,(1,2)).tolist(),
                 axes=np.sum(purchased,(0,1,2)).tolist(),receipts=purchased,
                 old_initial=old_hits[0],old_final=old_hits[-1],old_min=min(old_hits),
                 old_max_flips=max(old_changes),old_worst_drop=old_hits[0]-min(old_hits),
                 anchors=sum(len(m.anchors) for m in students),moved=sum(s['step']>1.e-10 for s in changes),
                 constrained=sum(s['scale']<1.-1.e-10 for s in changes),
                 min_slack=min([s['slack'] for s in changes]+[0.]),
                 mean_step=sum(s['step'] for s in changes)/max(1,len(changes)),
                 pre_joint=int(np.all(pre,axis=-1).sum()),pre_axis=np.sum(pre,0).tolist(),
                 peak_bytes=payload,weights=[m.w.tolist() for m in students])
    elapsed = dict(total=perf_counter()-began,microseconds=np.percentile(times,[50,95]).tolist())
    return np.array(curve),stats,elapsed,bank


def fixed(test: list,scores: dict,bank: dict) -> dict:
    routes = {}
    for key in ('qwen','last','lexical','rule','cache'):
        vals = []
        for s in (w for g in test for w in g):
            words = parts(s)
            pair = []
            for axis in range(2):
                pos = dict(last=2,rule=chosen_clause(words,axis)).get(key,0)
                i = int(np.argmax(scores[words[pos]][axis]))
                if key=='lexical':
                    i = lexical(s,axis)
                if key=='cache':
                    i = bank.get((s,axis),i)
                pair.append(i)
            vals.append(pair)
        routes[key] = np.array(vals).reshape(9,8,2)
    return routes


def summarize(routes: dict) -> dict:
    target = np.array(list(product(range(3),repeat=2)))[:,None,:]
    hits = {k:(v==target).all(-1) for k,v in routes.items()}
    draws = np.random.default_rng(39132).integers(8,size=(10000,8))
    signs = np.array(list(product((-1,1),repeat=8)))
    details = {}
    for k,v in routes.items():
        c = hits[k]
        diff = hits['online'].sum(0)-c.sum(0)
        quantile = np.quantile(diff[draws].mean(1)*100/9,[.025,.975])
        err = v!=target
        details[k] = dict(joint=int(c.sum()),by_word=c.sum(0).tolist(),
                          by_pair=c.sum(1).tolist(),correct=(~err).sum((0,1)).tolist(),
                          only_time=int((err[...,0]&~err[...,1]).sum()),
                          only_space=int((err[...,1]&~err[...,0]).sum()),
                          both=int(err.all(-1).sum()),
                          repaired=int((hits['online']&~c).sum()),harmed=int((c&~hits['online']).sum()),
                          online_minus=[100*float(diff.sum())/72,*quantile.tolist()],
                          paired_p=float((signs@diff>=diff.sum()).mean()))
    return details


def run() -> tuple:
    inputs = files()
    train,test = corpus()
    previous()
    scores = load()
    target = np.array(list(product(range(3),repeat=2)))[:,None,:]
    metrics,timing,routes = {},{},{}
    bank = {}
    for mode in MODES:
        mirror = metrics['online']['receipts'] if mode=='same' else None
        curve,stats,times,bought = fit(train,test,scores,mode,mirror)
        routes[mode] = curve[-1]
        if mode=='online':
            bank = bought
        stats['exam_curve'] = (curve==target).all(-1).sum((1,2)).tolist()
        metrics[mode],timing[mode] = stats,times
    routes.update(fixed(test,scores,bank))
    details = summarize(routes)
    ok = all(details[k]['online_minus'][1]>0 for k in ('qwen','cache','lexical','rule'))
    ok &= metrics['online']['old_worst_drop']<=1
    if (metrics['direct']!=metrics['online'] or not np.array_equal(routes['online'],routes['direct'])
            or not np.array_equal(routes['qwen'],routes['cache'])):
        raise ValueError('Storage or exact cache mismatch')
    if files()!=inputs:
        raise ValueError('Moving inputs')
    export = dict(schema=1,plan=LOCK,types=TYPES,phrases=test,
                  routes={k:v.tolist() for k,v in routes.items()})
    result = dict(inputs=inputs,passed=ok,teaching=metrics,evaluations=details,timing=timing)
    return json.loads(json.dumps(export)),result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    verify = p.parse_args().verify
    if not verify and (REPORT.exists() or ROUTES.exists()):
        raise FileExistsError('Use --verify')
    export,result = run()
    if verify:
        old = json.loads(REPORT.read_bytes())
        result.pop('timing')
        old.pop('timing')
        if result!=old or json.loads(ROUTES.read_bytes())!=export:
            raise ValueError('Routes differ')
        print('E39 language replay matched')
    else:
        for dst,data in ((ROUTES,export),(REPORT,result)):
            with dst.open('x') as f:
                json.dump(data,f,indent=1,ensure_ascii=False,allow_nan=False)
                f.write('\n')
        print({k:m['joint'] for k,m in result['evaluations'].items()},result['passed'])
