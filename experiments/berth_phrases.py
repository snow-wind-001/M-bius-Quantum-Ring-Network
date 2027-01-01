"""E37B. Two new phrases and one replication per spatial operator."""
from __future__ import annotations

import json
import numpy as np

from experiments import berth_text as text

NEW = (
    ('就看这颗子将要放下的那个交叉点', '取中心这一处，不把周围算进来'),
    ('看这个位置四方紧挨着的那些点，取平均', '算一下沿棋盘线一步就到的相邻点的平均数'),
    ('把这个位置左上右上左下右下紧邻四点的数值平均', '取与它共用小方格且隔角相望的那些点的均值'),
)
BANK = tuple((group[1],*extra) for group,extra in zip(text.SPACE,NEW,strict=True))
PATH = text.FILE.with_name('berth_phrases.json')


def lock() -> dict:
    return {p:text.sha256((text.ROOT/p).read_bytes()).hexdigest()
            for p in ('analysis/berth_clarify_plan.md','experiments/berth_phrases.py',
                      'analysis/results/berth_text.json',*text.lock())}


def scores() -> dict:
    old = json.loads(text.FILE.read_bytes())
    extra = json.loads(PATH.read_bytes())
    assert extra['inputs']==lock()
    return {k:np.array(v) for k,v in {**old['scores'],**extra['scores']}.items()}


if __name__=='__main__':
    from experiments.loom_encode import Encoder, torch
    torch.set_num_threads(1)
    encoder = Encoder()
    extra = {k:text.encode(encoder,1,k).tolist() for group in NEW for k in group}
    if PATH.exists():
        for word,v in extra.items():
            np.testing.assert_allclose(scores()[word],v,atol=2.e-4,rtol=1.e-4)
            assert np.argmax(scores()[word])==np.argmax(v)
    else:
        with PATH.open('x') as f:
            json.dump(dict(inputs=lock(),scores=extra,tokens=encoder.tokens),
                      f,indent=2,ensure_ascii=False)
    print(extra)
