"""Exploratory mechanism checks after a complete independent GPU replay of E38."""
from __future__ import annotations

import argparse
from copy import copy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from analysis.estuary38_loop_score import evaluate, train, panel, interval
from experiments.estuary38_loop_data import split,download,require
from experiments.estuary38_loop_qwen import Qwen
from experiments.estuary38_loop_woz import OUT, ROOT, files, deterministic, FINGERPRINT
from mqr.studies.estuary38_loop_woz import Online, classify

PLAN = ROOT/'analysis/estuary38_loop_extra_plan.md'
LOCK = '4169f43701596c607297f524d6e1bb9f9c99b7ccb8e256b4c8798ec4cbe08156'
SAVE = OUT.with_name('estuary38_loop_extra.json')


def compare(actual,expected,key='') -> float:
    """Require exact decisions. Bound nondeterministic fp32 gradient differences separately."""
    if isinstance(actual,dict):
        require(set(actual)==set(expected),'Mismatched keys')
        return max(compare(v,expected[k],k) for k,v in actual.items())
    if key in ('min_rate','max_rate','avg_logit_shift','avg_pulse','mean_step',
               'min_slack','last_gate_change','mean_abs','max_abs','replay_error'):
        diff = abs(actual-expected)
        require(diff<=2.e-5,'Float mismatch '+key+' '+str(diff))
        return diff
    require(actual==expected,'Decision or statistic mismatch '+key)
    return 0.


def cross_counts(pairs: np.ndarray, out: np.ndarray, y: np.ndarray) -> dict:
    """Each rectangle is a connected component of the bipartite sentence graph."""
    n = total = perfect = both = opposite = partial = 0
    for person,answers,truth in zip(pairs,out,y,strict=True):
        for x,v,label in zip(person,answers,truth,strict=True):
            for after in np.unique(x[:,1]):
                k = x[:,1]==after
                require(k.sum()==2 and label[k].sum()==0,'Not a single-sentence exchange')
                n += 1
                both += int((v[k]==label[k]).all())
                opposite += int(v[k].sum()==0)
            remaining = set(x[:,0].tolist())
            while remaining:
                first = min(remaining)
                z = x[x[:,0]==first,1]
                k = np.isin(x[:,1],z)
                require(k.sum()==4 and len(set(x[k,0].tolist()))==2,'Incomplete four corners')
                remaining.difference_update(x[k,0].tolist())
                correct = int((v[k]==label[k]).sum())
                total += 1
                perfect += int(correct==4)
                partial += int(correct>=3)
    return dict(interventions=n,flipped=opposite,both_correct=both,blocks=total,
                perfect=perfect,three_or_more=partial)


def summarize(pairs,out,target,lexical):
    correct = out==target
    lexical_correct = lexical==target
    return dict(correct=int(correct.sum()),fixed=int((correct&~lexical_correct).sum()),
                harmed=int((~correct&lexical_correct).sum()),
                last_two=interval(correct[:,1:].mean((1,2))*100),
                counters=cross_counts(pairs,out,target))


def simple(reader,data):
    a,b,c,y = data
    def features(p):
        raw = classify(reader.query[p]).prod(-1)
        return torch.stack([reader.cue[p].prod(-1),raw,-torch.ones_like(raw)],-1)
    totals = torch.zeros(6,3,device=a.device)
    hits = torch.zeros(2,device=a.device)
    scalar,choice = [],[]
    def guess(p):
        z = features(p)
        return (classify(totals[:,:1]*z[:,:,0]),
                z.gather(2,totals.argmax(1)[:,None,None].expand(-1,p.size(1),1)).squeeze(2))
    for j in range(3):
        for t in range(4):
            p = a[:,j,t:t+1]
            decision = torch.stack(guess(p))
            label = y[p].prod(-1)
            hits += (decision==label).sum((1,2))
            totals += features(p)[:,0]*label
        z,w = guess(b[:,j])
        scalar.append(z)
        choice.append(w)
    test = guess(c[None].expand(6,-1,-1))
    output = {}
    for j,(k,history) in enumerate((('scalar',scalar),('select',choice))):
        output[k] = (torch.stack(history,1).cpu().numpy(),int(hits[j]),
                     float((test[j]==y[c].prod(-1)).float().mean()))
    return output


class Additive:
    """Only bias, earlier and later main effects. No explicit cross products."""

    def __init__(self,reader):
        self.reader,self.query,self.engine = reader,reader.query,reader.engine

    def score(self,pairs,theta,path):
        mask = torch.ones_like(theta)
        mask[:,7:] = 0.
        return self.reader.score(pairs,theta*mask,path)


def frozen_tests(reader,data):
    """Train once on the locked pathway. Alter only amplitude after each course."""
    a,b,c,y = data
    model = Online(reader,'live',len(a))
    values = {k:[] for k in ('live','cut','linear','negative','double')}
    def score(p,w,key):
        if key not in ('negative','double'):
            return reader.score(p,w,key)[0]
        # Alter response only. All first-stage inputs and trained parameters are fixed.
        after = p[:,1]
        proxy = copy(reader)
        class Scale:
            def response(self,ids,m):
                if key=='negative':
                    return reader.engine.response(ids,-m)
                cap = reader.cap[after]
                return reader.engine.response(ids,torch.minimum(torch.maximum(2*m,-cap),cap))
        proxy.engine = Scale()
        return proxy.score(p,w,'live')[0]
    for j in range(3):
        for t in range(4):
            p = a[:,j,t]
            model.decide(p)
            model.update(y[p].prod(-1))
        with torch.no_grad():
            w = model.theta.repeat_interleave(8,0)
            for key in values:
                q = score(b[:,j].reshape(-1,2),w,key)
                values[key].append(q.view(6,8))
        if j<2:
            model.seal()
    return {k:torch.stack(v,1) for k,v in values.items()}


def extra(reader,data,baseline):
    a,b,c,y = data
    x = b.cpu().numpy()
    target = y[b].prod(-1).cpu().numpy()
    lexical = reader.cue[b].prod(-1).cpu().numpy()
    results = {}
    frozen = frozen_tests(reader,data)
    for key,z in frozen.items():
        pred = classify(z).cpu().numpy()
        diff = (frozen['live']-z).abs()
        rec = summarize(x,pred,target,lexical)
        rec.update(mean_abs=float(diff.mean()),max_abs=float(diff.max()),
                   changed=int((classify(frozen['live'])!=classify(z)).sum()),
                   bound_below=int((diff<z.abs()).sum()))
        if key in ('live','cut','linear'):
            ref = baseline['runs'][key if key=='live' else 'same_'+key]
            require(rec['correct']==ref['correct'] and rec['changed']==ref['flips_from_live'],
                    'Intervention replay')
        results['frozen_'+key] = rec
    for key,(out,online,natural) in simple(reader,data).items():
        r = summarize(x,out,target,lexical)
        r.update(prequential=online,natural=natural)
        results[key] = r
    for k,out in (('lexical',lexical),('qwen',classify(reader.query[b]).prod(-1).cpu().numpy())):
        results[k] = summarize(x,out,target,lexical)
    uncued = copy(reader)
    uncued.cue = torch.zeros_like(reader.cue)
    for name,v,paths in (('add',Additive(reader),('live','linear','cut')),
                         ('no_cue',uncued,('live','cut'))):
        for branch in paths:
            report,out,_,_ = train(v,data,branch)
            rec = summarize(x,out,target,lexical)
            rec.update(prequential=report['prequential'],natural=report['natural']['mean'],
                       old=report['old'],moved=report['moved'])
            if name=='add' and branch=='cut':
                require(rec['counters']['perfect']==0,'Additive threshold impossibility')
            results[name+'_'+branch] = rec
    return results


def main(verify: bool) -> None:
    if SAVE.exists() and not verify:
        raise FileExistsError('Use --verify')
    require(sha256(PLAN.read_bytes()).hexdigest()==LOCK,'Extra plan lock')
    torch.set_num_threads(1)
    torch.manual_seed(38071)
    torch.backends.cuda.matmul.allow_tf32 = False
    r = json.loads(OUT.read_bytes())
    lock = files()
    require(r['input_files']==lock,'Inputs')
    text,tags,streams,natural,meta = split(download())
    require(meta==r['data'],'Corpus split')
    data = panel(tags,streams,natural,'cuda')
    seconds = sorted({i for v in data[:3] for i in v[...,1].reshape(-1).tolist()})
    reader = Qwen(text,seconds).reader()
    replay = evaluate(reader,data)
    replay.update(data=meta,input_files=lock,model=reader.engine.stats,source=FINGERPRINT,
                  peak_bytes=0,seconds=0.)
    error = compare(deterministic(replay),deterministic(r))
    print('E38 primary counts reproduced, fp32 max diagnostic error',error,flush=True)
    result = extra(reader,data,r)
    require(files()==lock,'Moving inputs')
    out = dict(lock=LOCK,primary=sha256(OUT.read_bytes()).hexdigest(),replay_error=error,
               code=sha256(Path(__file__).read_bytes()).hexdigest(),results=result)
    if verify:
        compare(out,json.loads(SAVE.read_bytes()))
        print('Exploratory replay matched')
    else:
        with SAVE.open('x') as f:
            json.dump(out,f,indent=2,allow_nan=False)
            f.write('\n')
        print({k:v['correct'] for k,v in result.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
