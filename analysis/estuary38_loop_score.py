"""Locked E38 course evaluator. Only aggregates leave memory."""
from __future__ import annotations

from itertools import product
from time import perf_counter

import numpy as np
import torch

from mqr.studies.estuary38_loop_woz import Online, classify

MODES = ('live','cut','linear','fresh','unprotected')


def panel(tags: list, streams: list, natural: list, device: str) -> tuple:
    """Disjoint training and exam source indices, with complete held-out contrasts."""
    a = torch.tensor([[v[0] for v in s] for s in streams],device=device)
    b = torch.tensor([[v[1] for v in s] for s in streams],device=device)
    c = torch.tensor(natural,device=device).reshape(-1,2)
    if a.shape!=(6,3,4,2) or b.shape!=(6,3,8,2):
        raise ValueError('Unexpected task budget')
    k = torch.bincount(torch.cat([a.flatten(),b.flatten(),c.flatten()]),minlength=len(tags))
    if not (k[a]==1).all() or not (k[b]==2).all() or not (k[c]==1).all():
        raise ValueError('Repeated or missing input')
    y = torch.tensor(tags,device=device)
    for pair in (a,b,c.view(-1,4,2)):
        labels = y[pair].prod(-1)
        if (labels.sum(-1)!=0).any() or (y[pair].sum(-2)!=0).any():
            raise ValueError('Marginal label imbalance')
    for j in range(2):
        z = torch.zeros_like(y)
        z.scatter_add_(0,b[...,j].flatten(),y[b].prod(-1).flatten())
        if z.any():
            raise ValueError('Nonzero single-input advantage')
    return a,b,c,y


def interval(values: np.ndarray) -> list:
    if values.shape!=(6,):
        raise ValueError('One value per student')
    draws = np.random.default_rng(38072).integers(6,size=(10000,6))
    q = np.quantile(values[draws].mean(1),[.025,.975])
    return [float(values.mean()),float(q[0]),float(q[1])]


def contrast(values: np.ndarray) -> dict:
    null = np.array(list(product((-1,1),repeat=6)))@values
    return dict(pp=interval(values),p=float(np.mean(null>=values.sum()-1.e-10)))


@torch.no_grad()
def predict(reader, pairs, theta, path):
    if theta.ndim==2:
        theta = theta[:,None,:]
    params = theta.expand(*pairs.shape[:-1],11).reshape(-1,11)
    z,_,_ = reader.score(pairs.reshape(-1,2),params,path)
    return classify(z.view(pairs.shape[:-1]))


def acquired(hits: np.ndarray) -> dict:
    """7/8 is the first score of at least 80%. Misses keep a penalty of five."""
    good = hits>=7
    stable = np.logical_and.accumulate(good[...,::-1],axis=-1)[...,::-1]
    def measure(mask):
        t = np.where(mask.any(-1),mask.argmax(-1),5)
        return dict(mean=float(t.mean()),counts=[int((t<=j).sum()) for j in range(5)])
    return dict(first=measure(good),stable=measure(stable),novel=int((~good[...,0]&good[...,-1]).sum()),
                lost=int((good[...,0]&~good[...,-1]).sum()))


def synchronize(device: torch.device) -> None:
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def train(reader, data, mode: str) -> tuple:
    """A single shared learner per person, or a fresh one for every task."""
    a,b,c,y = data
    train_y,quiz_y = y[a].prod(-1),y[b].prod(-1)
    path = mode if mode in ('cut','linear') else 'live'
    n = len(a)
    synchronize(a.device)
    start = perf_counter()
    used = reader.engine.count
    courses = []
    hits = torch.zeros(n,3,5,dtype=torch.long,device=a.device)
    drop = torch.zeros(n,2,dtype=torch.long,device=a.device)
    flip = torch.zeros_like(drop)
    steps,logical,anchors = [],[],0
    head_time = 0.
    overhead = 0
    equiv = {'same_cut':[],'same_linear':[]}
    end_preds,trained = [],[]
    for j in range(3):
        if j==0 or mode=='fresh':
            model = Online(reader,path,n,protect=mode!='unprotected')
        for t in range(5):
            if t:
                synchronize(a.device)
                begin = perf_counter()
                before = reader.engine.count
                p = model.decide(a[:,j,t-1])
                logical.append(p==train_y[:,j,t-1])
                result = model.update(train_y[:,j,t-1])
                steps.append(result)
                synchronize(a.device)
                head_time += perf_counter()-begin
                overhead += reader.engine.count-before
            out = predict(reader,b[:,j],model.theta,path)
            hits[:,j,t] = (out==quiz_y[:,j]).sum(-1)
            if j and t:
                for i in range(j):
                    w = trained[i] if mode=='fresh' else model.theta
                    old = predict(reader,b[:,i],w,path)
                    loss = hits[:,i,4]-(old==quiz_y[:,i]).sum(-1)
                    drop[:,i] = torch.maximum(drop[:,i],loss)
                    flip[:,i] = torch.maximum(flip[:,i],(old!=end_preds[i]).sum(-1))
        end_preds.append(out)
        trained.append(model.theta.detach().clone())
        if mode=='live':
            for key,alt in (('same_cut','cut'),('same_linear','linear')):
                equiv[key].append(predict(reader,b[:,j],model.theta,alt))
        if j<2 and mode!='fresh':
            before = reader.engine.count
            synchronize(a.device)
            begin = perf_counter()
            anchors += model.seal()
            synchronize(a.device)
            head_time += perf_counter()-begin
            overhead += reader.engine.count-before
    held = c[None].expand(n,-1,-1)
    alt_scores = {}
    def natural_score(branch):
        count = predict(reader,held,model.theta,branch)==y[c].prod(-1)
        return dict(mean=float(count.float().mean()),per_student=count.sum(-1).tolist(),unique=len(c))
    natural = natural_score(path)
    if mode=='live':
        for key,alt in (('same_cut','cut'),('same_linear','linear')):
            alt_scores[key] = natural_score(alt)
    synchronize(a.device)
    duration = perf_counter()-start
    packed = {k:torch.stack([s[k] for s in steps]).cpu().numpy() for k in steps[0]}
    factors = packed['factor']
    if not all(np.isfinite(z).all() for z in packed.values()):
        raise ValueError('Nonfinite update report')
    h = hits.cpu().numpy()
    if (h[:,0,0]!=4).any():
        raise ValueError('Inconsistent cold start')
    result = dict(course_hits=h.sum(0).tolist(), acquisition=acquired(h),
                  total=int(h[:,:,-1].sum()), paid=int(factors.size), prequential=int(torch.stack(logical).sum()),
                  old=interval(drop.float().cpu().numpy().mean(1)*12.5),
                  flip=interval(flip.float().cpu().numpy().mean(1)*12.5),max_drop=int(drop.max()),
                  anchors=anchors,levels=[int((factors==f).sum()) for f in (1.,.5,.125,0.)],
                  moved=int((packed['norm']>1.e-8).sum()), mean_step=float(packed['norm'].mean()),
                  grad_nonzero=int((packed['feedback_grad']>1.e-8).sum()),
                  avg_pulse=float(packed['pulse'].mean()),avg_logit_shift=float(packed['change'].mean()),
                  min_slack=float(packed['floor'].min()),last_gate_change=float((model.theta[:,:2]-.1).norm(dim=1).mean()),
                  natural=natural,forward_rows=reader.engine.count-used,training_rows=overhead,
                  seconds=duration,train_seconds=head_time)
    extras = {k:(torch.stack(v,1).cpu().numpy(),alt_scores[k]) for k,v in equiv.items() if v}
    return result,torch.stack(end_preds,1).cpu().numpy(),extras,h


def evaluate(reader,data) -> dict:
    a,b,c,y = data
    target = y[b].prod(-1).cpu().numpy()
    runs,outputs,curves = {},{},{}
    for mode in MODES:
        r,out,extras,history = train(reader,data,mode)
        runs[mode],outputs[mode],curves[mode] = r,out,history
        for key,(q,natural) in extras.items():
            runs[key],outputs[key] = dict(natural=natural),q
        print(mode,r['total'],r['levels'],round(r['seconds'],3),flush=True)
    for name,field in (('qwen',reader.query),('lexical',reader.cue)):
        outputs[name] = classify(field[b]).prod(-1).cpu().numpy()
        shots = classify(field[c]).prod(-1)==y[c].prod(-1)
        runs[name] = dict(natural=dict(mean=float(shots.float().mean()),unique=len(c)))
    primary = (outputs['live']==target).mean(-1)
    for name,out in outputs.items():
        hit = (out==target)
        late = hit[:,1:].mean((1,2))
        row = runs[name]
        row.update(correct=int(hit.sum()),last_two=interval(100*late),
                   difference=contrast(100*(primary[:,1:].mean(1)-late)),
                   per_student=hit.sum(2).tolist(),flips_from_live=int((out!=outputs['live']).sum()),
                   late_flips=int((out[:,1:]!=outputs['live'][:,1:]).sum()))
        if name in curves:
            cold = (curves['live'][:,1:,0]<7)&(curves[name][:,1:,0]<7)
            row['common_cold'] = [int(cold.sum()),int((cold&(curves['live'][:,1:,4]>=7)).sum()),
                                  int((cold&(curves[name][:,1:,4]>=7)).sum())]
    passed = all(runs[k]['difference']['pp'][1]>0 for k in ('cut','same_cut','linear'))
    return dict(runs=runs,passed=passed)
