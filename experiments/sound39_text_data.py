"""E39. Authored Chinese instructions only. No examples from user conversations."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/sound39_text_plan.md'
LOCK = '8ccabc4a3123d4ec8c0a7999af3a878b11f7f17c77320f241266f82fc18df8d8'
RESULTS = ROOT/'analysis/results'
CACHE = RESULTS/'sound39_text_cache.json'
ROUTES = RESULTS/'sound39_text_routes.json'
REPORT = RESULTS/'sound39_text.json'
TIME = (
    ('照目前的盘面','往前撤四着','回到八着以前'),
    ('眼前的局面','四手以前的局面','八手以前的局面'),
    ('一手也别撤','回退4手','回退8手'),
    ('按当下盘面','按四手前的盘面','按八手前的盘面'),
    ('此时的棋盘','倒数四手前的棋盘','倒数八手前的棋盘'),
    ('留在当前','退回四步','退回八步'),
)
SPACE = (
    ('查目标交点自己','算横竖紧贴各点的均值','算斜向紧贴各点的均值'),
    ('落点自身','上下左右的平均','四个斜角的平均'),
    ('只算本点','求十字四邻的平均','求对角邻居的平均'),
    ('候选点本身','紧邻的上下左右平均','紧邻的斜向四点平均'),
    ('就看这一格','看正上正下和左右四邻的均值','看沿两条对角线紧贴的均值'),
    ('只读中心落子点','横竖四邻取平均','四个斜邻取平均'),
)
BLIND_TIME = (
    ('棋谱先停在最新这一手','从末尾倒带四手','从末尾倒带八手'),
    ('现在这张盘','撤掉末尾四手的盘','撤掉末尾八手的盘'),
    ('不要退谱，留在此刻','朝前翻四手','朝前翻八手'),
    ('刚落完这手的盘面','最近四着没下时的盘面','最近八着没下时的盘面'),
    ('用眼下的形势','还原到四手之前','还原到八手之前'),
    ('按实战此刻','把末尾4手抹掉','把末尾8手抹掉'),
    ('保持最新局面','退掉最后四着','退掉最后八着'),
    ('黑白都不用悔棋','黑白各悔两手','黑白各悔四手'),
)
BLIND_SPACE = (
    ('只报要落那一点','正北正南正东正西紧挨的点取平均','东北西北东南西南紧挨的点取平均'),
    ('拟下处自己的归属','与拟下处共线的四个紧邻的平均归属','与拟下处斜着挨的几个点的平均归属'),
    ('量那一子脚下','横向和纵向贴着的都算进去求均值','斜线上贴着的都算进去求均值'),
    ('候选落脚点自己','十字上相距一格的点的均值','沿对角方向隔一格的点的均值'),
    ('就取交叉点本身','算它上下左右各一格的平均','算它四个斜角各一格的平均'),
    ('只记着子点','沿水平和垂直方向就近取平均','沿斜方向就近取平均'),
    ('只管它本身','取正向四邻的均值','取斜向四邻的均值'),
    ('读落子那一个交点','汇总与它共边的四格求平均','汇总与它只共角的四格求平均'),
)
TYPES = ('direct','reversed','correction','confirm_reject','reject_confirm','interference',
         'partial_correction','arithmetic')


def phrase(t: int,s: int,j: int,blind: bool) -> str:
    """One self-contained instruction. The role of each distractor is fixed before inference."""
    rng = random.Random(39130+int(blind)*1000+100*t+10*s+j)
    a,b = (t+rng.choice((1,2)))%3,(s+rng.choice((1,2)))%3
    times,spaces = (BLIND_TIME,BLIND_SPACE) if blind else (TIME,SPACE)
    u,v = times[j][t],spaces[j][s]
    k = (j+1) % len(times)
    f,g = times[k][a],spaces[k][b]
    if blind:
        forms = [
            f'帮我复盘，{u}，{v}就好。',
            f'我要的是{v}，请在{u}上量。',
            f'我最初的说法是“{f}，{g}”。等等，刚说错了，最后请{u}，{v}。',
            f'这次定为{u}，只取{v}。别用刚才提过的“{f}，{g}”。',
            f'把“{f}，{g}”这个提法排除掉。真正的要求是{u}，{v}。',
            f'本来想{f}，{g}。我得先把四张棋谱分给八位同学。十字星是书名，跟题意无关。现在我改主意了，{u}，{v}。',
            f'先{f}，{v}。位置照旧，时间改一下，{u}。',
            f'黑白轮流走，一着算一手。所以，{u}，再{v}。'
        ]
        return forms[j]
    forms = [
        f'麻烦{u}，{v}。',
        f'先试试“{f}，{g}”。更正，最终选{u}，{v}。',
        f'请{u}，{v}。不要“{f}，{g}”这套办法。',
        f'别用“{f}，{g}”。我选的是{u}，{v}。',
        f'原来定的是{f}，{g}。我数了八个人，分成四桌。改口了，{u}，{v}。',
        f'先{u}，{g}。时间保留，位置改成{v}。'
    ]
    return forms[j]


def parts(s: str) -> tuple[str,str,str]:
    clauses = [v.strip() for v in s.split('。') if v.strip()]
    return s,clauses[0],clauses[-1]


def corpus() -> tuple:
    if sha256(PLAN.read_bytes()).hexdigest()!=LOCK:
        raise ValueError('Plan changed')
    train = []
    rng = random.Random(39131)
    for j in range(6):
        group = [(phrase(t,s,j,False),(t,s)) for t in range(3) for s in range(3)]
        rng.shuffle(group)
        train.append(group)
    test = [[phrase(t,s,j,True) for j in range(8)] for t in range(3) for s in range(3)]
    unique = [s for g in train for s,_ in g]+[s for g in test for s in g]
    if len(set(unique))!=126:
        raise ValueError('Duplicate instructions')
    return train,test
