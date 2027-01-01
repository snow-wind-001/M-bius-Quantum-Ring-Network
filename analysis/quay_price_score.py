"""Evaluate price decisions and within-course randomly timed equal-spend counterfactuals."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from experiments import quay_price as c
from analysis.quay_stream_score import masks
from analysis.quay_score import compute, describe, pair, FRESH, THRESHOLD, interval, INDICATORS

OUT = c.FILE.with_name('quay_price_score.json')


def alternative(z, main: dict) -> dict:
    moves = z['value_alt_moves']
    real = z['value_moves'][:,FRESH]
    curve = z['value_alt_curves']
    buys = moves[...,4].sum(2)
    np.testing.assert_array_equal(buys,real[...,4].sum(2))
    np.testing.assert_array_equal(buys,(curve>=0).sum(-1)-1)
    common = np.cumsum(real[...,4],axis=-1)-real[...,4]<12
    np.testing.assert_array_equal(moves[common],real[common])
    np.testing.assert_array_equal(curve[:,:,:13],z['value_curves'][:,:,:13])
    tip = np.take_along_axis(curve,buys[:,:,None],axis=-1)[:,:,0]
    ok = curve>=THRESHOLD
    fail = np.where((curve>=0)&~ok,np.arange(33),-1).max(-1)
    values = dict(fee=buys,first=np.where(ok.any(-1),ok.argmax(-1),33),
                  stable=np.where(tip>=THRESHOLD,fail+1,33),
                  online=moves[...,5].mean(-1),final=tip/1024.,unseen=z['value_alt_text']/4096.,
                  endfail=(tip<THRESHOLD).astype(float))
    return dict(share=int(common.sum()),changed=int((moves[...,4]!=real[...,4]).any(2).sum()),
                means={k:float(values[k].mean()) for k in INDICATORS},
                vs={k:interval((main[k]-values[k]).mean(1)) for k in INDICATORS})


def main() -> None:
    raw = json.loads(c.META.read_text())
    assert raw['inputs']==c.lock() and raw['hash']==sha256(c.FILE.read_bytes()).hexdigest()
    assert raw['seeds']==list(c.SEEDS) and raw['methods']==list(c.METHODS)
    results = {}
    with np.load(c.FILE,allow_pickle=False) as z:
        mask = masks(z['block'])
        for arm in c.METHODS:
            x = compute(z,arm)
            d = describe(x,mask)
            d['considered'],d['rejected'] = z[arm+'_decisions'].sum(0).tolist()
            if arm=='value':
                primary = x
                d['matched'] = alternative(z,x)
            else:
                d['vs'] = pair(primary,x,mask)
            results[arm] = d
            print(arm,round(d['bill'][0],2),*[round(d['whole'][k],4) for k in INDICATORS[1:]],
                  d['fail'],d['endfail'],d['considered'],d['rejected'])
    if OUT.exists():
        assert json.loads(OUT.read_text())==results
    else:
        with OUT.open('x') as f:
            json.dump(results,f,indent=2,allow_nan=False)
            f.write('\n')


if __name__=='__main__':
    main()
