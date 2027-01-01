"""E46. Freeze six sets of new spatial paraphrases before computing any logits."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from experiments.soundings45_coach import ROOT, WEIGHTS, local_encoder, parse
from experiments.soundings45_fusion import env

OUT = env.DATA/'strait46_words.json'
PHRASES = (
    ('请直接读出该交叉点的归属，不做邻域平均', '沿水平和垂直方向各走一格，取这些邻点的归属均值', '请平均紧挨该点的几个斜向邻点的归属'),
    ('只用落子位置这一格，不算它旁边的格子', '取东南西北四个贴邻交叉点的均值，越界略去', '只比较左上右上左下右下紧邻各点的平均值'),
    ('请把目光留在这一格，仅读它的数值', '请计算与这格共边的格子的平均归属', '请计算与这格仅共一个角的格子的平均归属'),
    ('无需观察周围，单看棋落下的那个点', '只对上、下、左、右各一格处的有效数值求平均', '不看正方向，只平均斜向一步能到的格子'),
    ('我先前说要看邻居，现在改成只看这颗棋所在的交叉点', '撤销看本点的要求，改看横向纵向紧邻这一格的点的均值', '我改主意了，最后只算四个对角邻点的平均数'),
    ('周围再好也不算，只读候选点自身的归属', '跳过中心点，取与其曼哈顿距离为一的棋盘位置的平均值', '取横坐标和纵坐标都恰好相差一的合法位置的平均值'),
)


def inputs() -> dict:
    return dict(model=WEIGHTS, files=env.lock(('experiments/strait46_words.py',
        'analysis/strait46_plan.md','experiments/soundings45_coach.py','experiments/berth_text.py',
        'experiments/loom_encode.py')))


def load() -> dict:
    result = json.loads(OUT.read_bytes())
    assert result['inputs']==inputs()
    assert set(result['scores'])=={s for row in PHRASES for s in row}
    return result['scores']


if __name__=='__main__':
    start = perf_counter()
    locked = inputs()
    e = local_encoder('cuda')
    scores = {s:parse(e,s) for row in PHRASES for s in row}
    assert len(scores)==18 and inputs()==locked
    if OUT.exists():
        for s,v in load().items():
            np.testing.assert_allclose(scores[s],v,atol=2.e-4,rtol=1.e-4)
    else:
        with OUT.open('x') as f:
            json.dump(dict(scores=scores,inputs=locked,tokens=e.tokens,seconds=perf_counter()-start),
                      f,ensure_ascii=False,indent=1,allow_nan=False)
    print(len(load()),'new instructions')
