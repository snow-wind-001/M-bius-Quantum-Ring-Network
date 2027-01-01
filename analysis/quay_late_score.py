"""Fresh comparisons of post-twelve acquisition and independent post-twelve label counts."""
from __future__ import annotations

from hashlib import sha256
import json
import numpy as np

from experiments import quay_late as d
from analysis.quay_score import FRESH, compute, describe, pair
from analysis.quay_stream_score import masks

OUT = d.FILE.with_name('quay_late_score.json')


def main() -> None:
    meta = json.loads(d.META.read_text())
    assert meta['inputs']==d.lock() and meta['hash']==sha256(d.FILE.read_bytes()).hexdigest()
    assert meta['seeds']==list(d.SEEDS) and meta['modes']==list(d.VARIANTS)
    out = {}
    with np.load(d.FILE,allow_pickle=False) as z:
        groups = masks(z['mixed_block'])
        for v in d.VARIANTS:
            p = 'mixed_'+v
            x = compute(z,p)
            r = describe(x,groups)
            moves = z[p+'_moves'][:,FRESH]
            buy = moves[...,4].astype(bool)
            late = buy&(buy.cumsum(-1)>12)
            r['renewed'] = int((late&(moves[...,:2]!=moves[...,6:8]).any(-1)).sum())
            r['late_purchases'] = int(late.sum())
            if v in ('carry','confident'):
                assert not r['renewed']
            assert r['late_purchases']==np.maximum(x['fee']-12,0).sum()
            if v=='aim':
                main_group = x
            else:
                r['vs'] = pair(main_group,x,groups)
            out[v] = r
            print(v,round(r['bill'][0],3),*[round(r['whole'][k],4) for k in ('first','stable','online','final')],
                  r['fail'],r['endfail'],r['late_purchases'],r['renewed'])
    if OUT.exists():
        assert json.loads(OUT.read_text())==out
    else:
        with OUT.open('x') as f:
            json.dump(out,f,allow_nan=False,indent=2)
            f.write('\n')


if __name__=='__main__':
    main()
