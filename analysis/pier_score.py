"""Group courses before resampling. Every student contributes to every contrast."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.prism_score import FRESH, slices
from analysis.quay_score import compute, describe, pair
from experiments import pier_trial as core


def groups(block: np.ndarray) -> dict:
    """Masks for the three nonoverlapping changes, without exposing them to the student."""
    changes = block>=0
    edges = np.diff(changes.astype(int),axis=1,prepend=0)
    start,stop = edges==1, edges==-1
    assert (start.sum(1)==3).all() and (stop.sum(1)==3).all()
    def first3(a):
        return a | np.roll(a,1,1) | np.roll(a,2,1)
    g = slices(list(range(len(block))),'stable')
    g.update(one=changes&(block<2),two=block==2,onset=start,shock=first3(start),
             subsequent=changes&~start,other=~changes,disrupted=changes)
    g['return'] = first3(stop)
    assert not (g['return']&changes).any()
    g['two_first'] = g['two'] & start
    g['two_rest'] = g['two'] & ~start
    assert all(m.any(1).all() for m in g.values())
    return g


def diagnostics(z, arm: str, g: dict) -> dict:
    a = z[arm+'_audit']
    paid = z[arm+'_moves'][:,FRESH][...,4].astype(bool)
    prob,count,v,best,gap,change,post = np.moveaxis(a,-1,0)
    assert np.array_equal(paid,post>=0)
    assert np.array_equal(count,paid.cumsum(-1)-paid)
    after = np.where(paid,post,prob)
    np.testing.assert_allclose(after[:,:,:-1],prob[:,:,1:],atol=1.e-13)
    state = z[arm+'_posterior']
    np.testing.assert_allclose(prob[:,:,0],state[:,:,0,0],atol=1.e-13)
    np.testing.assert_allclose(after[:,:,-1],state[:,:,1,0],atol=1.e-13)
    checked = paid & (v>=0)
    results = {}
    for group in ('whole','one','two','two_first','two_rest','other'):
        sel = checked & g[group][:,:,None]
        arr = dict(paid=int(paid[g[group]].sum()),checked=int(sel.sum()),
                   masses=[float(after[g[group]][:,k].mean()) for k in (3,7,11,15,23,31)])
        if sel.any():
            assert (best[sel]>0.).all()
            ratio = v[sel]/best[sel]
            arr.update(low=float(ratio.min()),relative=float(ratio.mean()),
                       changed=int(change[sel].sum()),gap=float(gap[sel].mean()))
        results[group] = arr
    return results


def verify(path: Path, inputs: dict, seeds: tuple, exam: int) -> None:
    data = json.loads(path.with_suffix('.json').read_text())
    assert data['inputs']==inputs and data['hash']==sha256(path.read_bytes()).hexdigest()
    assert data['seeds']==list(seeds) and data['exam']==exam and data['fields']==list(core.q.FIELDS)


def summarize(path: Path, inputs: dict, seeds: tuple, exam: int, arms: tuple) -> dict:
    verify(path,inputs,seeds,exam)
    out = {}
    with np.load(path,allow_pickle=False) as z:
        masks = groups(z['block'])
        for i,arm in enumerate(arms):
            x = compute(z,arm)
            d = describe(x,masks)
            d['audit'] = diagnostics(z,arm,masks)
            if not i:
                main = x
            else:
                d['vs'] = pair(main,x,masks)
            out[arm] = d
            print(arm,round(d['bill'][0],2),d['endfail'],
                  *('%.2f %.2f %.2f %.2f'%(d[g]['stable'],100*d[g]['final'],
                      100*d[g]['online'],d[g]['fee']) for g in ['whole','two','one','other']))
    target = path.with_name(path.stem+'_score.json')
    if target.exists():
        assert json.loads(target.read_text())==out
    else:
        with target.open('x') as f:
            json.dump(out,f,allow_nan=False,indent=2)
            f.write('\n')
    return out


if __name__=='__main__':
    from experiments import pier_confirm as a
    summarize(core.q.OUT/'pier_dev.npz',core.lock('analysis/pier_dev_plan.md'),
              tuple(range(34401,34413)),340024,tuple(core.POLICIES))
    result = summarize(a.FILE,a.lock(),a.SEEDS,a.EXAM,a.ARMS)
    assert result['floor']['audit']['whole']['low']>=.88-1.e-12
