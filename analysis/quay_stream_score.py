"""Within-student contrasts of independent and correlated knowledge masks."""
from __future__ import annotations

import json
from hashlib import sha256

import numpy as np

from analysis.quay_score import compute, describe, pair, slices
from experiments import quay_stream as b

OUT = b.FILE.with_name('quay_stream_score.json')


def masks(block: np.ndarray) -> dict:
    changing = block>=0
    edges = np.diff(changing.astype(int),axis=1,prepend=0)
    start = edges==1
    end = edges==-1
    assert np.all(start.sum(1)==end.sum(1)) and not changing[:,0].any()
    def three(mask: np.ndarray) -> np.ndarray:
        return mask | np.roll(mask,1,axis=1) | np.roll(mask,2,axis=1)
    out = slices(b.SEEDS,'stable')
    out.update(disrupted=changing,other=~changing,shock=three(start),onset=start,subsequent=changing&~start)
    out['return'] = three(end)
    assert not (out['return']&changing).any()
    for name,select in [('one',(block==0)|(block==1)),('two',block==2)]:
        if select.any():
            assert select.any(1).all()
            out[name] = select
    return out


def main() -> None:
    raw = json.loads(b.META.read_text())
    assert raw['inputs']==b.lock() and raw['hash']==sha256(b.FILE.read_bytes()).hexdigest()
    assert raw['seeds']==list(b.SEEDS) and raw['modes']==list(b.MODES)
    out = {}
    with np.load(b.FILE,allow_pickle=False) as z:
        for world in b.WORLDS:
            block = z[world+'_block']
            selects = masks(block)
            methods = {}
            data = {}
            for arm in b.MODES:
                name = world+'_'+arm
                x = compute(z,name)
                data[arm] = x
                d = describe(x,selects)
                if arm!='carry':
                    d['vs'] = pair(data['carry'],x,selects)
                post = z[name+'_posterior']
                np.testing.assert_allclose(post.sum(-1),1.,rtol=0.,atol=1.e-13)
                if arm=='carry':
                    np.testing.assert_allclose(post[:,1:,0],.72*post[:,:-1,1]+.07,atol=1.e-13,rtol=0.)
                elif arm=='uniform':
                    np.testing.assert_allclose(post[:,:,0],.25,atol=1.e-13,rtol=0.)
                true_mask = np.select([block==-1,block==0,block==1],[3,2,1],default=0)
                correct = (post.argmax(-1)==true_mask[:,:,None]).mean(0).mean(0)
                d['recognized'] = correct.tolist()
                methods[arm] = d
                print(world,arm,round(d['bill'][0],2),*[round(d[k]['stable'],3)
                      for k in ('whole','onset','subsequent','return')],
                      round(d['whole']['online'],4),round(d['whole']['final'],4),
                      d['fail'],d['endfail'])
            methods['uniform']['vs_coupled'] = pair(data['uniform'],data['coupled'],selects)
            out[world] = methods
    if OUT.exists():
        assert json.loads(OUT.read_text())==out
    else:
        with OUT.open('x') as f:
            json.dump(out,f,allow_nan=False,indent=2)
            f.write('\n')


if __name__=='__main__':
    main()
