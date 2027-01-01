"""Pair people, score every lesson including non-attainment and exact-key returns."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.prism_trial import FILE, inputs, periods
from analysis.loom_score import interval

FRESH = np.arange(42)%7!=6
NAMES = ('fee','first','stable','final','online','fail','pass80','start','end')


def measures(data, prefix: str) -> dict:
    curve, moves = data[prefix+'curve'], data[prefix+'moves']
    fees = moves[:,:,:,:,4].sum((2,3)).astype(int)
    assert np.array_equal(fees, (curve>=0).sum(2)-1) and not fees[:,~FRESH].any()
    assert (curve[:,:,0]<820)[:,FRESH].all()
    last = np.take_along_axis(curve,fees[:,:,None],axis=-1)[...,0]
    ok = curve>=820
    first = np.where(ok.any(2),ok.argmax(2),33)
    failure = np.where((curve>=0) & ~ok,np.arange(33),-1).max(2)
    stable = np.where(last>=820,failure+1,33)
    online = moves[:,:,:,:,5].mean((2,3))
    gate = data[prefix+'gate']
    v = dict(fee=fees,first=first,stable=stable,final=last/1024.,online=online,
             fail=(first==33).astype(float),pass80=(last>=820).astype(float),
             start=gate[:,:,0],end=gate[:,:,1])
    return {k:val[:,FRESH] for k,val in v.items()} | dict(visit=online[:,~FRESH].mean(1),
        updates=data[prefix+'turns'],time=data[prefix+'elapsed'])


def slices(seeds: list, world: str) -> dict:
    n = len(seeds)
    masks = {'whole':np.ones((n,36),bool)}
    for k,v in (('early',slice(0,12)),('late',slice(24,36))):
        mask = np.zeros((n,36),bool)
        mask[:,v] = True
        masks[k] = mask
    if world=='break':
        b = np.stack([periods(seed,world) for seed in seeds])
        masks.update(disrupted=b,other=~b)
        for k,code in (('shock',1),('return',-1)):
            mask = np.diff(b.astype(int),axis=1,prepend=0)==code
            masks[k] = mask | np.roll(mask,1,1) | np.roll(mask,2,1)
            assert np.all(masks[k].sum(1)==6)
    return masks


def average(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (v*mask).sum(1)/mask.sum(1)


def paired(a: dict, b: dict, masks: dict) -> dict:
    d = {name:{k:interval(average(a[k]-b[k],mask)) for k in NAMES} for name,mask in masks.items()}
    savings = (a['fee']-b['fee']).sum(1)
    better = (a['final']-b['final']).mean(1)>=0
    clean = (a['online']-b['online']).mean(1)>=0
    valid = (a['first']<33)&(b['first']<33)&(b['first']>0)
    gain = 1.-a['first'][valid]/b['first'][valid]
    return dict(bill=interval(savings),saved=int((savings<0).sum()),joint=int(((savings<0)&better&clean).sum()),
                visit=interval(a['visit']-b['visit']),quicker=int((a['first']<b['first']).sum()),
                slower=int((a['first']>b['first']).sum()),valid=len(gain),
                gain=float(gain.mean()) if len(gain) else None,sections=d)


def score(path: Path, locks: dict) -> dict:
    result = dict(digest=sha256(path.read_bytes()).hexdigest())
    with np.load(path,allow_pickle=False) as arr:
        assert json.loads(str(arr['inputs'])) == locks
        seeds, modes = arr['seeds'].tolist(), arr['modes'].tolist()
        result.update(seeds=seeds,modes=modes)
        for world in arr['worlds'].tolist():
            masks = slices(seeds,world)
            groups = {}
            for mode in modes:
                prefix = world+'_'+mode+'_'
                x = measures(arr,prefix)
                if mode==modes[0]:
                    main = x
                sums = x['fee'].sum(1)
                steps = x['updates'][arr[prefix+'moves'][:,:,:,:,4].reshape(x['updates'].shape)>0]
                d = {name:{k:float(average(x[k],mask).mean()) for k in NAMES}
                     for name,mask in masks.items()}
                groups[mode] = dict(bill=interval(sums),visit=interval(x['visit']),sections=d,
                    trend={k:interval(average(x[k],masks['late'])-average(x[k],masks['early'])) for k in NAMES},
                    allpass=int(x['pass80'].all(1).sum()),passed=int(x['pass80'].sum()),
                    paid=int(sums.sum()),fail=int(x['fail'].sum()),zero_step=int((steps==0.).sum()),
                    step=float(steps.mean()),time=x['time'].mean(0).tolist(),
                    curve=[int((x['first']<=k).sum()) for k in range(33)],
                    vs=paired(main,x,masks) if x is not main else {})
                print(world,mode,round(sums.mean(),2),*(round(d['whole'][k],4) for k in
                      ('first','stable','final','online')),int(x['fail'].sum()),
                      *[round(d.get('shock',d['whole'])[k],4) for k in ('fee','stable','final')])
            result[world] = groups
    out = path.with_name(path.stem+'_score.json')
    if out.exists():
        assert result==json.loads(out.read_bytes())
    else:
        with out.open('x') as f:
            json.dump(result, f, allow_nan=False)
            f.write('\n')
    return result


if __name__=='__main__':
    score(FILE,inputs())
