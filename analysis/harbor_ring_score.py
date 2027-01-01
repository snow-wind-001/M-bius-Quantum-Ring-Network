"""All paid judgments, unseen-history exams, failed tasks and student-paired intervals."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.harbor_ring import (
    ARMS, CLOCK, COST, FIELDS, FILE, META, SEEDS, SIZE, WORLDS, sources, stream,
)

OUTPUT = FILE.with_name('harbor_ring_score.json')
GROUPS = dict(all=range(11),anchor=[0,1,3,5,7,9],new=[2,4,6,8,10],
              changed=[4,8],unchanged=[2,6,10],early=[2,4],late=[8,10])
PAIRS = ('reset','full','pool','three','commute','packed','packed_full')


def load() -> dict:
    meta = json.loads(META.read_text())
    assert meta['digest']==sha256(FILE.read_bytes()).hexdigest()
    assert meta['sources']==sources()
    with np.load(FILE,allow_pickle=False) as z:
        return {k:z[k] for k in z}


def layout() -> tuple:
    loc,remaining = [],[]
    for seed in SEEDS:
        _, cues, _, _, tasks = stream(seed)
        masks = (tasks[:,None,:]==cues[None,:,:2]).all(-1)
        new = np.stack([np.flatnonzero(row)[:40] for row in masks])
        available = np.ones(576,bool)
        available[new] = False
        loc.append(new)
        remaining.append(available)
    return np.array(loc),np.array(remaining)


def person(archive: dict, wi: int, mi: int, partitions: tuple) -> tuple:
    idx,other = partitions
    records = archive['records'][:,wi,mi]
    variables = dict(zip(FIELDS,np.moveaxis(records,-1,0),strict=True))
    cost = dict(zip(COST,archive['cost'][:,wi,mi].T,strict=True))
    r = np.arange(len(SEEDS))[:,None,None]
    blocks = {k:v[r,idx] for k,v in variables.items()}
    exam = archive['exam'][:,wi,mi]
    old = archive['old'][:,wi,mi]
    assert np.array_equal(exam[:,:,-1],old[:,np.arange(11),np.arange(11)])
    worst = np.where(old<0,SIZE,old).min(1)
    paid = np.cumsum(blocks['buy'],axis=-1)
    ok = 5*exam.astype(np.int32) >= 4*SIZE
    np.testing.assert_array_equal(ok,exam/SIZE>=.8)
    clocks = np.concatenate((np.zeros_like(paid[:,:,:1]),paid),axis=-1)
    first = np.where(ok,clocks,41).min(-1)
    stable = np.where(np.minimum.accumulate(ok[:,:,::-1],axis=-1)[:,:,::-1],clocks,41).min(-1)
    assert (first<=stable).all()
    per = dict(bill=variables['buy'].sum(1),monitor=variables['monitor'].sum(1),
               update=variables['gain'].sum(1),resets=variables['reset'].sum(1),
               total_action=variables['hit'].mean(1),
               review=(variables['hit']*other).sum(1)/other.sum(1),
               review_fee=(variables['buy']*other).sum(1),occupancy=cost['reserved']/576,
               exit_old=old[:,-1,:-1].mean(1)/SIZE,**cost)
    raw = dict(fee=paid[:,:,-1],first=first,stable=stable,online=blocks['hit'].mean(2),
               zero=ok[:,:,0],fail=~ok[:,:,-1],drop=(exam[:,:,-1]-worst)/SIZE,
               end=exam[:,:,-1]/SIZE,old=old[:,-1]/SIZE,
               reset=blocks['reset'].sum(2),never=first==41)
    assert np.array_equal(raw['fee'].sum(1)+per['review_fee'],per['bill'])
    result = {group+'_'+k:v[:,list(g)].mean(1)
              for group,g in GROUPS.items() for k,v in raw.items()}
    return {**per,**result}, raw


def estimate(diff: dict, weights: np.ndarray) -> dict:
    matrix = np.stack(list(diff.values()),1)
    lo,hi = np.percentile(weights @ matrix,[2.5,97.5],axis=0)
    return dict(zip(diff,np.stack((matrix.mean(0),lo,hi),axis=1).tolist(),strict=True))


def main() -> None:
    arrays = load()
    ids = np.random.default_rng(3450700).integers(48,size=(10000,48))
    weights = np.stack([np.bincount(r,minlength=48) for r in ids])/48
    parts = layout()
    out = dict(source={str(p.name):sha256(p.read_bytes()).hexdigest() for p in
                       (Path(__file__),META,CLOCK)})
    for wi,world in enumerate(WORLDS):
        methods,paired,persons = {},{},{}
        for mi,mode in enumerate(ARMS):
            data,raw = person(arrays,wi,mi,parts)
            persons[mode] = data
            x = {k:float(v.mean()) for k,v in data.items()}
            methods[mode] = dict(mean=x,totals={k:int(raw[k][:,list(GROUPS['new'])].sum())
                    for k in ('zero','fail','never','reset')},
                    by_task={k:v.mean(0).tolist() for k,v in raw.items()})
            print(world,mode,*[round(x[k],5) for k in
                  ('bill','total_action','new_fee','new_first','new_stable','new_end','new_online',
                   'exit_old','all_drop','steps','shadow','occupancy')])
        for mode in PAIRS:
            paired[mode] = estimate({k:v-persons[mode][k] for k,v in persons['grow'].items()},weights)
        d = paired['reset']
        x = paired['full']
        passed = dict(reuse=(d['new_fee'][2]<0 and d['new_stable'][2]<0 and
                             min(d['new_end'][1],d['new_online'][1])>=-.01),
                      demand=(x['steps'][2]<0 and min(x['total_action'][1],x['exit_old'][1])>=-.01))
        out[world] = dict(methods=methods,grow_minus=paired,primary=passed)
    if OUTPUT.exists():
        assert out==json.loads(OUTPUT.read_text())
    else:
        with OUTPUT.open('x') as f:
            json.dump(out,f,separators=(',',':'),allow_nan=False)


if __name__=='__main__':
    main()
