"""Student-paired cost, speed and retention on separated formal and held-out roles."""
from __future__ import annotations

from hashlib import sha256
import json
import numpy as np

from experiments import quay_trial as e
from analysis.loom_score import interval
from analysis.prism_score import slices, average, FRESH

OUT = e.FILE.with_name('quay_score.json')
THRESHOLD = 820
INDICATORS = ('fee','first','stable','final','online','unseen','endfail')


def check() -> None:
    meta = json.loads(e.META.read_text())
    assert meta['inputs']==e.lock() and meta['hash']==sha256(e.FILE.read_bytes()).hexdigest()
    assert meta['seeds']==list(e.SEEDS) and meta['fields']==list(e.FIELDS) and meta['exam']==e.EXAM
    assert meta['arms']=={k:list(v) for k,v in e.ARMS.items()}


def compute(z, prefix: str) -> dict:
    fetch = lambda key:z[prefix+'_'+key]
    scores,rows,moves,curves = map(fetch,('scores','rows','moves','curves'))
    r = dict(zip(e.FIELDS,rows.transpose(2,0,1)))
    fees = moves[:,:,:,4].sum(2)
    assert not fees[:,~FRESH].any()
    assert np.array_equal(fees[:,FRESH],r['paid'])
    assert np.array_equal(moves[...,4]>0,moves[...,8]>=0)
    assert (moves[~(moves[...,4]>0)][:,6:]==-1).all()
    assert np.array_equal(r['paid'],(curves>=0).sum(2)-1)
    assert np.array_equal(r['hits'],moves[...,5][:,FRESH].sum(2))
    assert np.all(curves[:,:,0]<THRESHOLD)
    ok = curves>=THRESHOLD
    first = np.where(ok.any(2),ok.argmax(2),33)
    diag = np.arange(36)
    begin = scores[:,diag,diag,:].astype(float)/[1024.,4096.]
    assert np.array_equal(begin[:,:,0]*1024.,np.take_along_axis(curves,
        r['paid'].astype(int)[:,:,None],axis=2)[:,:,0])
    miss = np.where((curves>=0)&~ok,np.arange(33),-1).max(2)
    sustained = np.where(begin[:,:,0]*1024>=THRESHOLD,miss+1,33)
    at_end = scores[:,-1,:35].mean(axis=1)/[1024.,4096.]
    drop = np.stack([scores[:,j,j,:].astype(float)-scores[:,j:,j,:].min(1)
                     for j in range(35)],axis=1).mean(1)/[1024.,4096.]
    if not prefix.endswith('_nearest'):
        assert not drop[:,0].any()
    return dict(fee=r['paid'],first=first,stable=sustained,online=r['hits']/32,
                final=begin[:,:,0],unseen=begin[:,:,1],old=at_end[:,0],rewrite=at_end[:,1],
                fold=drop[:,0],ftext=drop[:,1],visit=moves[...,5][:,~FRESH].mean((1,2)),
                fail=first==33,endfail=(sustained==33).astype(float),
                bill=r['paid'].sum(1),raw=r,time=fetch('elapsed').mean(0))


def pair(m: dict, r: dict, subsets: dict) -> dict:
    results = {}
    for k in ('bill','visit','old','rewrite','fold','ftext'):
        results[k] = interval(m[k]-r[k])
    for name,mask in subsets.items():
        results[name] = {k:interval(average(m[k]-r[k],mask)) for k in INDICATORS}
    less = m['bill']<r['bill']
    better = less.copy()
    for k in ('final','online','old','rewrite'):
        dif = m[k]-r[k]
        better &= (dif.mean(1) if dif.ndim==2 else dif)>=0
    valid = (m['first']<33)&(r['first']<33)&(r['first']>0)
    results['gain'] = float((1.-m['first'][valid]/r['first'][valid]).mean()) if valid.any() else None
    results.update(valid=int(valid.sum()),joint=int(better.sum()),saved=int(less.sum()))
    results['trend'] = {}
    for k in ('stable','fee','first'):
        gap = m[k]-r[k]
        results['trend'][k] = interval(gap[:,24:].mean(1)-gap[:,:12].mean(1))
    return results


def describe(x: dict, masks: dict) -> dict:
    r = x['raw']
    totals = {k:int(r[k].sum()) for k in ('paid','zero','reuse','forced','add','changed')}
    totals.update(norm=float(r['norm'].sum()/totals['paid']),peak=int(r['nbytes'].max()),
                  memory=float(r['nbytes'][:,-1].mean()),mean_bytes=float(r['nbytes'].mean()))
    result = dict(totals=totals,fail=int(x['fail'].sum()),endfail=int(x['endfail'].sum()),
                  allpass=int((~x['endfail'].astype(bool)).all(1).sum()),seconds=x['time'].tolist(),
                  curve=[int((x['first']<=j).sum()) for j in range(33)])
    for k in ('bill','old','rewrite','fold','ftext','visit'):
        result[k] = interval(x[k])
    for name,mask in masks.items():
        result[name] = {k:float(average(x[k],mask).mean()) for k in INDICATORS}
        result[name].update({k:float(average(r[k],mask).mean()) for k in ('p_board','p_time')})
    return result


def main() -> None:
    check()
    out = {}
    with np.load(e.FILE,allow_pickle=False) as z:
        for world,arms in e.ARMS.items():
            masks = slices(e.SEEDS,'stable' if world=='stable' else 'break')
            if world=='partial':
                block = z[world+'_block']
                assert np.array_equal(masks['disrupted'],block>=0)
                masks.update(board=block==0,history=block==1)
            results = {}
            for name in arms:
                x = compute(z,world+'_'+name)
                d = describe(x,masks)
                if name=='split':
                    primary = x
                else:
                    d['vs'] = pair(primary,x,masks)
                results[name] = d
                print(world,name,*(round(d['whole'][k],4) for k in ('first','stable','online','final')),
                      *(round(d[k][0],4) for k in ('bill','old','rewrite','fold','ftext')),
                      d['fail'],d['endfail'],d['totals']['forced'])
            out[world] = results
    if OUT.exists():
        assert json.loads(OUT.read_text())==out
    else:
        with OUT.open('x') as f:
            json.dump(out,f,indent=2,allow_nan=False)
            f.write('\n')


if __name__=='__main__':
    main()
