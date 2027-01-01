"""E39 post hoc transfer, with locked receipts and a new 36-instruction panel."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.berth_text import CUES, FILE as OLD
from experiments.sound39_text_data import ROOT, REPORT, ROUTES, RESULTS, corpus, parts
from experiments.sound39_text_encode import load
from experiments.sound39_text_transfer_encode import FILE, PLAN, LOCK, DATA
from experiments.sound39_text_transfer_data import extra
from mqr.studies.sound39_text import Reader, KEEP, chosen_clause, lexical, design


PRED = RESULTS/'sound39_text_extra_routes.json'
SUMMARY = RESULTS/'sound39_text_transfer.json'
TYPES = ('colloquial','keep_time','keep_space','reject_last')


def views(w: str,i: int,scores: dict) -> tuple:
    strings = parts(w)
    rr = np.array([scores[s][i] for s in strings])
    picked = chosen_clause(strings,i)
    q = rr.argmax(1)
    four = np.array([q[0],q[picked],lexical(w,i),lexical(strings[picked],i)])
    return design(strings,rr,i,'online'),four,int(q[1])


def choose(four: np.ndarray,reliability: np.ndarray) -> int:
    weights = np.exp2(reliability-reliability.max())
    return int(np.argmax(np.bincount(four,weights,minlength=3)))


def train_shared(scores: dict,paid: list) -> tuple:
    train,_ = corpus()
    r = Reader()
    logits = np.zeros((2,4))
    steps = []
    pre = [0,0]
    old = json.loads(OLD.read_bytes())['scores']
    xx,yy = [],[]
    for i in range(2):
        for label,group in enumerate(CUES[i]):
            for w in group:
                xx.append(design((w,w,w),np.tile(old[w],(3,1)),i,'online'))
                yy.append(label)
    def old_score():
        return int(((np.stack(xx)@r.w).argmax(1)==yy).sum())
    retention = [old_score()]
    for j,g in enumerate(train):
        for k,(w,labels) in enumerate(g):
            batch = [views(w,i,scores) for i in range(2)]
            decisions = [(int((x@r.w).argmax()),choose(four,logits[i])) for i,(x,four,_) in enumerate(batch)]
            for student in range(2):
                pre[student] += int(all(decisions[i][student]==labels[i] for i in range(2)))
            for i,(x,four,_) in enumerate(batch):
                if paid[j][k][i]:
                    logits[i] += four==labels[i]
                    r.decide(x,True)
                    steps.append(r.pay(labels[i]))
                    retention.append(old_score())
        r.seal()
    return r.w,logits,dict(pre_shared=pre[0],pre_mix=pre[1],anchors=len(r.anchors),
                           old_min=min(retention),old_initial=retention[0],old_final=retention[-1],
                           purchased=r.count,constrained=sum(s['scale']<1.-1.e-10 for s in steps),
                           moved=sum(s['step']>1.e-10 for s in steps))


def predictions(test,scores,r,weights,counts):
    table = {}
    for k,g in enumerate(test):
        for j,w in enumerate(g):
            for i in range(2):
                x,four,first = views(w,i,scores)
                models = {key:int((x@np.array(r[key]['weights'][i])).argmax())
                          for key in ('online','unprotected','same','full')}
                models.update(qwen=int(four[0]),rule=int(four[1]),cache=int(four[0]),lexical=int(four[2]),
                              lex_rule=int(four[3]),shared=int((x@weights).argmax()),mix=choose(four,counts[i]))
                models['scope'] = first if KEEP[i].search(parts(w)[2]) else models['online']
                for name,p in models.items():
                    if name not in table:
                        table[name] = np.empty((len(test),len(g),2),int)
                    table[name][k,j,i] = p
    return {k:v.tolist() for k,v in table.items()}


def report(table):
    y = np.array(list(product(range(3),repeat=2)))[:,None,:]
    out = {}
    for k,v in table.items():
        a = np.array(v)==y
        out[k] = dict(total=int(a.all(-1).sum()),joint=a.all(-1).sum(0).tolist(),
                      axis=a.sum((0,1)).tolist())
    return out


def execute() -> tuple:
    if sha256(PLAN.read_bytes()).hexdigest()!=LOCK:
        raise ValueError('Transfer plan')
    primary = json.loads(ROUTES.read_bytes())
    raw = json.loads(REPORT.read_bytes())
    paid = raw['teaching']['online']['receipts']
    first = load()
    more = json.loads(FILE.read_bytes())
    if more['plan']!=LOCK or more['max_error']>.001:
        raise ValueError('Model check')
    w,logits,diag = train_shared(first,paid)
    old_table = predictions(primary['phrases'],first,raw['teaching'],w,logits)
    for key,value in old_table.items():
        if key in primary['routes'] and value!=primary['routes'][key]:
            raise ValueError('Primary route changed '+key)
    test = extra()
    new_table = predictions(test,more['scores'],raw['teaching'],w,logits)
    export = dict(schema=1,plan=LOCK,types=list(TYPES),phrases=test,routes=new_table)
    inputs = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in
              (PLAN,DATA,Path(__file__),REPORT,ROUTES,FILE,Path(__file__).with_name('sound39_text_transfer_encode.py'))}
    summary = dict(inputs=inputs,original=report(old_table),new=report(new_table),
                   shared=w.tolist(),expert_counts=logits.tolist(),training=diag,
                   paid_axes={k:np.sum(v['receipts'],(0,1)).tolist() for k,v in raw['teaching'].items()})
    return export,summary


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    verify = p.parse_args().verify
    if not verify and (PRED.exists() or SUMMARY.exists()):
        raise FileExistsError(PRED)
    e,s = execute()
    if verify:
        if e!=json.loads(PRED.read_bytes()) or s!=json.loads(SUMMARY.read_bytes()):
            raise ValueError('Replay changed')
        print('Transfer replay matched')
    else:
        for path,values in ((PRED,e),(SUMMARY,s)):
            with path.open('x') as fp:
                json.dump(values,fp,ensure_ascii=False,allow_nan=False,indent=1)
                fp.write('\n')
        print(s['new'],s['training'])
