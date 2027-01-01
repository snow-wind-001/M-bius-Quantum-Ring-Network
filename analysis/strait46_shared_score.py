"""Freeze 126-parameter maps before evaluating every post-update behavior."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import strait46_stream as main
from analysis.strait46_guard_exam import hit_counts
from experiments import strait46_shared as trainer
from mqr.studies.strait46_student import L, R

OUT = main.run.env.DATA/'strait46_shared.json'


def score(w: np.ndarray, keys: np.ndarray, paid: np.ndarray, tasks: list,
          contrast: np.ndarray, tie: np.ndarray, answers: dict) -> np.ndarray:
    """The scorer receives only the current matrix and the evaluation key."""
    stop = 1+int(paid.sum())
    coefs = w[:stop].reshape(-1,9,14)
    out = np.zeros((27,109,120),np.uint16)
    start = 0
    for i,(truth,_) in enumerate(tasks):
        weights = coefs[start:]@keys[i]
        expected = answers[truth[2]][main.run.env.AXES.index(truth[:2])].ravel()
        out[i,start:stop] = hit_counts(weights,contrast,tie,expected)
        start += paid[i]
    return out


def slots(hits: np.ndarray, paid: np.ndarray) -> tuple:
    """Current lesson checkpoints and all post-closure times for the first 21 lessons."""
    close = paid.cumsum(1)
    total = close[:,-1:]
    where = (close-paid)[:,:,None]+np.minimum(paid[:,:,None],np.arange(5))
    i,j = np.indices(close.shape)
    fresh = hits[i[:,:,None],j[:,:,None],where]
    times = np.arange(109)
    valid = (times>=close[:,:21,None]) & (times<=total[:,:,None])
    retained = hits[:,:21][valid]
    starts = np.r_[0,valid.sum(-1).ravel().cumsum()[:-1]]
    np.testing.assert_array_equal(retained[starts],fresh[:,:21,-1].reshape(-1,120))
    return fresh,retained,starts


def aggregate(fresh: np.ndarray, stale: np.ndarray, starts: np.ndarray,
              users: np.ndarray, boards: np.ndarray) -> dict:
    """Keep the same resampled openings at closure and every test of the old skill."""
    old_grid = stale.astype(float)
    new_grid = fresh.reshape(-1,120).astype(float)
    batches = []
    for low in range(0,len(users),48):
        u,v = users[low:low+48],boards[low:low+48]
        s = v@old_grid.T
        r = v@new_grid.T
        assert np.array_equal(s,np.rint(s)) and np.array_equal(r,np.rint(r))
        worst = np.minimum.reduceat(s,starts,axis=1).reshape(-1,18,21).astype(np.int64)
        new = r.reshape(-1,18,27,5).astype(np.int64)
        loss = new[:,:,:21,-1]-worst
        assert loss.min()>=0
        def total(a):
            return (u[:,:,None]*a).sum((1,2))
        first,last = main.deadline(new)
        rows = dict(drop=total(loss),minimum=total(worst),max_loss=total(loss.max(2,keepdims=True)),
                    secure=total(worst>=main.LIMIT),initial=total(new[:,:,:21,-1]))
        for name,cut in (('novel',slice(21,24)),('wording',slice(24,27))):
            rows[name+'_time'] = total(last[:,:,cut])
            rows[name+'_n80'] = total(first[:,:,cut])
            rows[name+'_pass'] = total(new[:,:,cut,-1]>=main.LIMIT)
            rows[name+'_score'] = total(new[:,:,cut,-1])
        batches.append(rows)
    return {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}


def summary(draws: dict) -> dict:
    denom = dict(drop=21*43200,minimum=21*43200,max_loss=43200,secure=21,initial=21*43200)
    return {k:main.paired.interval(v,18*denom.get(k,3*43200 if k.endswith('_score') else 3))
            for k,v in draws.items()}


def ledger(arrays: dict, name: str, fresh: np.ndarray, stale: np.ndarray,
           starts: np.ndarray, paid: np.ndarray, tasks: list) -> dict:
    def field(k):
        return arrays[name+'_'+k]
    where = np.arange(108)<paid.sum(1)[:,None]
    steps = field('steps')[where]
    labels = dict(zip(trainer.model.FIELDS,steps.T))
    worst = np.minimum.reduceat(stale.sum(1),starts).reshape(18,21)
    drop = fresh[:,:21,-1].sum(-1).astype(int)-worst.astype(int)
    worst_by_person = drop.max(1)/43200.
    keys = field('keys')
    collision = []
    for i,lessons in enumerate(tasks):
        pairs = []
        for j,((t,s,y),_) in enumerate(lessons):
            for k in range(j):
                if lessons[k][0]==(t,s,-y) and np.array_equal(keys[i,j],keys[i,k]):
                    pairs.append([k,j])
        collision.append(pairs)
    return dict(nonzero=int((labels['step']>1.e-10).sum()),n=len(steps),
        steps=float(labels['step'].sum()),ratio=float(labels['step'].sum()/labels['radius'].sum()),
        conflicts=int(labels['conflict'].sum()),failures=int(labels['failed'].sum()),
        mean_error=float(labels['loss'].mean()),fallback=int(labels['fallback'].sum()),
        floor=float(labels['floor'].min()),slack=float(labels['slack'].min()),
        anchors=int((field('anchors')[:,:,-1]>0.).sum()),prequential=int(field('correct')[where].sum()),
        collisions=collision,maximum=float(worst_by_person.max()),worst=worst_by_person.tolist(),
        secure=int((worst>=main.LIMIT).sum()),
        closed=int((fresh[:,:21,-1].sum(-1)>=main.LIMIT).sum()),
        novel=int((fresh[:,21:24,-1].sum(-1)>=main.LIMIT).sum()),
        wording=int((fresh[:,24:,-1].sum(-1)>=main.LIMIT).sum()))


def gates(v: dict, cost: dict) -> dict:
    return dict(forgetting=v['drop'][2]<0.,minimum=v['minimum'][1]>0.,
                speed=v['novel_time'][2]<=.25,score=v['novel_score'][1]>-.01,
                passed=v['novel_pass'][1]>=-.05,steps=cost['nonzero']>=.95*cost['n'],
                length=cost['ratio']>=.75,verified=not cost['failures'] and cost['slack']>=-1.e-9)


def run() -> None:
    ref = json.loads(trainer.OUT.read_bytes())
    files = trainer.inputs()
    for seed in main.run.SEEDS:
        f = main.run.DIR/f'{seed}_switch.json'
        files[str(f)] = trainer.storage.digest(f)
    archive = trainer.OUT.with_suffix('.npz')
    assert files==ref['sources'] and ref['arrays']==main.digest(archive)
    panel = main.exam.cases()
    x,_,answers,points,_ = panel
    contrast = (x[:,:,R]-x[:,:,L]).reshape(9,-1).T.copy()
    tie = (points[:,R]<points[:,L]).ravel()
    tasks = [main.run.tasks(seed) for seed in main.run.SEEDS]
    users,boards = main.weights()
    log,estimates,comparisons,results,arrays,draws = {},{},{},{},{},{}
    with np.load(archive,allow_pickle=False) as records:
        paid = records['id_plain_paid']
        for name in trainer.ARMS:
            np.testing.assert_array_equal(paid,records[name+'_paid'])
            w,keys = records[name+'_theta'],records[name+'_keys']
            h = np.stack([score(w[i],keys[i],p,tasks[i],contrast,tie,answers)
                          for i,p in enumerate(paid)])
            fresh,stale,starts = slots(h,paid)
            arrays[name] = dict(hits=h)
            draws[name] = aggregate(fresh,stale,starts,users,boards)
            estimates[name] = summary(draws[name])
            log[name] = ledger(records,name,fresh,stale,starts,paid,tasks)
            print(name,log[name]['novel'],log[name]['nonzero'],flush=True)
    for prefix in ('id','public'):
        name = prefix+'_preserve'
        for method in ('plain','replay'):
            control = prefix+'_'+method
            delta = summary({k:d-draws[control][k] for k,d in draws[name].items()})
            comparisons[control] = delta
            results[control] = gates(delta,log[name])
    source = {str(p):main.digest(p) for p in [Path(__file__),trainer.OUT,archive,main.exam.OUT,
        main.exam.ARCHIVE,Path(main.__file__),Path('analysis/strait46_guard_exam.py')]}
    main.save(OUT,dict(ledger=log,estimates=estimates,difference=comparisons,
                       gates=results,sources=source,draws=2500,seed=main.paired.SEED),arrays)
    print(results)


if __name__=='__main__':
    run()
