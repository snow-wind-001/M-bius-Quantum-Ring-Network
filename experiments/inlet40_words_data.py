"""E40. Publicly authored, synthetic Go lesson messages. No actual user utterances."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from experiments.sound39_text_data import corpus
from experiments.sound39_text_transfer_data import extra

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/inlet40_words_plan.md'
RESULTS = ROOT/'analysis/results'
CACHE = RESULTS/'inlet40_words_cache.json'
ROUTES = RESULTS/'inlet40_words_routes.json'
REPORT = RESULTS/'inlet40_words.json'
NAMES = ('split','reverse_split','amend_time','amend_area','reject_tail','reject_head',
         'undo_area','undo_time','two_amendments','two_amendments_reverse','long_time','long_area')
TIMES = (
    ('看最近落完这手的棋盘','将实战退回四手','将实战退回八手'),
    ('按下完最后一着的形势','找出四着之前的形势','找出八着之前的形势'),
    ('现在就好','让棋谱后退4手','让棋谱后退8手'),
    ('保持此刻的局面','回溯四步看局面','回溯八步看局面'),
    ('用最新一步下完的盘','取末四手被抹去的盘','取末八手被抹去的盘'),
    ('就查当前形势','撤走最后的四枚落子','撤走最后的八枚落子'),
    ('时间选眼下','时间选四手之前','时间选八手之前'),
    ('最近实战着法全部保留','撤销最近的四手棋','撤销最近的八手棋'),
    ('以当前这手落定后为准','以退去4着后的棋局为准','以退去8着后的棋局为准'),
    ('按最新实战图来','请拿四着以前的图','请拿八着以前的图'),
    ('就用眼前这幅图','从现在往回数四手','从现在往回数八手'),
    ('实战进行到哪里就看到哪里','复盘至距今四着的地方','复盘至距今八着的地方'),
)
AREAS = (
    ('给出目标点本身的归属','给出上下左右紧贴它的点的平均归属','给出斜向紧贴它的点的平均归属'),
    ('仅看候选落脚处','将与它横竖相邻的值平均','将与它沿对角相邻的值平均'),
    ('只量黑子要下的那一点','量正上正下正左正右紧邻几处的均值','量左上左下右上右下紧邻几处的均值'),
    ('只读中心交点的结果','求与之共边的邻格的均值','求与之只共角的邻格的均值'),
    ('只测落子的位置','拿十字方向最近四点求平均','拿两条斜线上最近四点求平均'),
    ('要的是所选之处本身','要的是水平与竖直方向相接几处的平均','要的是斜向相接几处的平均'),
    ('看落点自己就行','取正南正北正东正西这圈邻点的均值','取西南东南西北东北这圈邻点的均值'),
    ('仅读棋子所在交点','上下左右每个方向走一格取平均','四个斜角每个方向走一格取平均'),
    ('数值只报中心点','数值报纵横四个邻点的平均','数值报四个斜邻点的平均'),
    ('量候选点本身即可','平均正向相邻交点的数值','平均对角相邻交点的数值'),
    ('只读落子的这一格','读十字四臂各一格的平均值','读与中心仅角相接的邻格的平均值'),
    ('范围限定在拟落子的交点','范围取最近的横向与纵向邻点平均','范围取最近的斜线邻点平均'),
)


def message(t: int,s: int,j: int) -> str:
    u,v = TIMES[j][t],AREAS[j][s]
    # Competing proposals are always wrong on their affected axis.
    x,y = TIMES[j][(t+1+j%2)%3],AREAS[j][(s+1+j%2)%3]
    filler = '我把讲义装进袋子。下周一再讨论官子。四号桌缺一把椅子。记得带上棋钟。八人一组坐好。先等大家准备完。'
    variants = (
        f'先{u}。学生都到齐了。接着{v}。',
        f'我想要的是{v}。等我拿笔。复盘的时候，{u}。',
        f'先按这个要求，{x}，{v}。等一下。位置不变，{u}。',
        f'先定下{u}，{y}。麻烦稍等。手数照旧，{v}。',
        f'做一次判断，{u}，{v}。忽略“{x}，{y}”。讲义等会再发。',
        f'“{x}，{y}”被否决。重新说明，{v}。还有，{u}。',
        f'请{u}，{v}。改成{y}。撤回刚才那句。',
        f'我需要{u}，{v}。手数我改一下，{x}。收回上一条。',
        f'最初想{x}，{y}。不对，先改一处，{u}。然后{v}。就这么定。',
        f'原案是{x}，{y}。先换成{v}。接下来{u}。以后就按这两处修订。',
        f'我们要{v}。原先打算{x}。{filler}改一下时间，{u}。',
        f'请你{u}。我还想{y}。{filler}读法换了，{v}。',
    )
    return variants[j]


def panel() -> list:
    data = [[message(t,s,j) for j in range(len(NAMES))] for t in range(3) for s in range(3)]
    train,old = corpus()
    known = {w for g in old+extra() for w in g}|{w for g in train for w,_ in g}
    unique = {w for g in data for w in g}
    if len(unique)!=108 or known.intersection(unique):
        raise ValueError('Repeated instruction')
    return data


def digest(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()
