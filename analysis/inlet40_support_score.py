"""E40C. Factor feature access and scoring capacity under dense external supervision."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from analysis import inlet40_change_score as base
from analysis.estuary38_stats import _interval
from experiments import inlet40_support as records
from mqr.studies.harbor_engine import features
from mqr.studies.inlet40_change import L,R,PRIOR,SnapshotRing,fields,require,views

OUT = records.env.DATA/'inlet40_support_score.json'
SEEDS = (4011,4012,4013)


def matrices(rows: list) -> tuple:
    x,truth,_,seen = base.exam_for(rows)
    full = np.empty((9,len(rows),16,174),np.float32)
    for j,case in enumerate(rows):
        board = records.env.GoBoard(10)
        queue,ring = base.ref.ref.Delay(8),SnapshotRing()
        for depth,p in enumerate(case['history'],1):
            board.play(p)
            queue.push(p)
            if depth>=8 and depth%4==0:
                ring.push(board,queue)
        maps = []
        for lag in range(3):
            b,h = ring.read(lag)
            maps.append(np.column_stack([fields(b),features(b,h)]))
        data = np.stack(maps)
        for i,query in enumerate(records.env.AXES):
            t,s = query
            d = views(data,query,case['points'])
            now = views(data,(0,s),case['points'])
            old = now-d
            np.testing.assert_allclose(d[:,:8],x[i,j],rtol=0,atol=1.e-13)
            full[i,j] = np.column_stack([d,now,old])
    return {'delta':x,'ends':full[...,np.r_[0:8,58:66,116:124]],'wide':full},truth,seen


def ridge(x: np.ndarray, truth: np.ndarray, shared: bool) -> np.ndarray:
    """Raw differences and binary responses, one weight vector or nine separate."""
    targets = 2.*truth-1.
    d = x[:,:,R]-x[:,:,L]
    width = x.shape[-1]
    splits = 1 if shared else 9
    out = []
    for z,y in zip(d.reshape(splits,-1,width),targets.reshape(splits,-1),strict=True):
        out.append(np.linalg.solve(z.T@z+4.*np.eye(width),z.T@y))
    return np.array(out)


def neural(x: np.ndarray,truth: np.ndarray,seed: int) -> tuple:
    """Small point scorer, fixed 12 passes, all nine operators shared."""
    torch.manual_seed(seed)
    obs = x.reshape(-1,16,x.shape[-1]).astype(np.float32)
    mean = obs.mean((0,1))
    scale = np.maximum(.05,obs.std((0,1)))
    v = torch.from_numpy((obs-mean)/scale)
    y = torch.from_numpy(truth.reshape(-1,120).astype(np.float32))
    model = nn.Sequential(nn.Linear(v.shape[-1],48),nn.SiLU(),nn.Linear(48,16),
                          nn.SiLU(),nn.Linear(16,1))
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    for _ in range(12):
        for indices in torch.randperm(len(v)).split(64):
            a = model(v[indices]).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(a[:,R]-a[:,L],y[indices])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(),mean,scale


def fit(x: dict,truth: np.ndarray) -> dict:
    readouts = dict(prior=PRIOR,shared=ridge(x['delta'],truth,True),
                    separate=ridge(x['delta'],truth,False))
    for name in ('delta','ends','wide'):
        readouts[name] = [neural(x[name],truth,seed) for seed in SEEDS]
    return readouts


def predict(readouts: dict,x: dict) -> dict:
    scores = {}
    for k,fit in readouts.items():
        if k=='prior':
            scores[k] = x['delta'] @ fit
        elif k in ('shared','separate'):
            scores[k] = (x['delta']*fit[:,None,None,:]).sum(-1)
        else:
            trials = []
            with torch.no_grad():
                for j,(model,mean,scale) in enumerate(fit):
                    v = torch.from_numpy((x[k].astype(np.float32)-mean)/scale)
                    trials.append(model(v).squeeze(-1).numpy())
                    scores[f'{k}_{SEEDS[j]}'] = trials[-1]
            scores[k] = np.mean(trials,axis=0)
    return scores


def evaluate(readouts: dict,record: list,disjoint: list) -> dict:
    x,truth,seen = matrices(record)
    for previous in disjoint:
        require(not seen.intersection(previous),'data overlap')
    disjoint.append(seen)
    scores = predict(readouts,x)
    rng = np.random.default_rng(400811)
    w = np.vstack([np.ones(120),rng.multinomial(120,np.full(120,1./120),2500)])
    values,correct,rows = {},{},{}
    for k,s in scores.items():
        v = ((s[:,:,R]-s[:,:,L]>1.e-12)==truth)
        count = v.reshape(9,120,360).sum(-1)
        correct[k] = count.tolist()
        values[k] = w@count.T/43200.
    for name,ix in [('level',slice(0,3)),('four',slice(3,6)),('eight',slice(6,9)),
                    ('change',slice(3,9)),('all',slice(0,9))]:
        rows[name] = {}
        for m,value in values.items():
            a = value[:,ix]
            rows[name][m] = dict(end=_interval(a.mean(1)),passed=int((a[0]>=.8).sum()),
                                per_task=a[0].tolist(),
                                vs_prior=_interval((a-values['prior'][:,ix]).mean(1)))
        rows[name]['contrasts'] = {f'{m}-{n}':_interval((values[m][:,ix]-values[n][:,ix]).mean(1))
                                  for m,n in [('wide','ends'),('ends','delta'),('delta','shared'),
                                              ('separate','shared')]}
    return dict(scores=rows,correct=correct,states=len(seen))


def main() -> None:
    torch.set_num_threads(1)
    train,y,seen = matrices(records.load(records.TRAIN))
    # Complete training before loading either evaluation panel.
    readouts = fit(train,y)
    disjoint = [seen]
    result = dict(seeds=list(SEEDS),train_states=len(seen),pairs=y.size,
                  params={m:sum(p.numel() for p in nets[0][0].parameters())
                          for m,nets in readouts.items() if isinstance(nets,list)})
    result['previous'] = evaluate(readouts,base.panel.load(),disjoint)
    result['fresh'] = evaluate(readouts,records.load(records.HOLD),disjoint)
    result['sources'] = {p.name:sha256(p.read_bytes()).hexdigest() for p in (
        records.TRAIN,records.HOLD,base.panel.BANK,Path(__file__),Path(base.__file__))}
    if OUT.exists():
        require(json.loads(OUT.read_bytes())==result,'different dense run')
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=1,allow_nan=False)
    for part in ('previous','fresh'):
        for task in ('level','change'):
            print(part,task,{k:round(v['end'][0],5) for k,v in
                             result[part]['scores'][task].items() if 'end' in v})


if __name__=='__main__':
    main()
