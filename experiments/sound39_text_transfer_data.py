"""Authored independent sentences for the E39 scope transfer diagnostic."""
from __future__ import annotations

from experiments.sound39_text_data import corpus

TIME = (
    ('棋局就停在眼下','从实战终点逆推四手','从实战终点逆推八手'),
    ('保留刚下完的棋盘','倒着回放四着之后停住','退到八着之前'),
    ('这手落完之后','黑白合计四步之前','黑白合计八步之前'),
    ('以眼前为准','用退四手时的情况','用退八手时的情况'),
)
SPACE = (
    ('只读拟落子之处','把直接连着它的横纵邻点平均','把沿斜线紧靠它的交点平均'),
    ('看落子处自身','对正上方正下方及左右方最近各点取均值','对左上右上左下右下最近各点取均值'),
    ('目标点本身的数值','仅在十字相邻的格子上求平均','仅在斜角相邻的格子上求平均'),
    ('只核实所选点','合算横竖四邻的平均','合算对角四邻的平均'),
)


def extra() -> list:
    rows = []
    for t in range(3):
        for s in range(3):
            a,b = (t+1+s%2)%3,(s+1+t%2)%3
            u,x,w,z = [v[t] for v in TIME]
            p,q,r,l = [v[s] for v in SPACE]
            rows.append([
                f'师傅，{p}吧，{u}。',
                f'我先说个方案，{x}，{SPACE[1][b]}。时间照旧，位置改成{q}。',
                f'先查{TIME[2][a]}的盘面，读{r}。位置保留，时间改成{w}。',
                f'{z}，{l}就行。不要再提“{TIME[3][a]}，{SPACE[3][b]}”这个方案。',
            ])
    train,old = corpus()
    all_phrases = [w for g in train for w,_ in g]+[w for g in old+rows for w in g]
    if len(set(all_phrases))!=162:
        raise ValueError('Duplicate instructions')
    return rows
