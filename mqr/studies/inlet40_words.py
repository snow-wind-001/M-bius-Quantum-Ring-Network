"""E40. Two temporal slots, shared constrained reader and an append-only turn memory."""
from __future__ import annotations

import re

import numpy as np

from mqr.studies.cove_student import Q, BASIS
from mqr.studies.sound39_text import PATTERNS, Reader, center, lexical

# These flags identify an affected axis, not the requested value on that axis.
HAS = (
    re.compile('|'.join(PATTERNS[0])+r'|局面|盘面|棋盘|退谱|回退|悔棋|回溯|实战|手前|着前|轮前|最新|往前|现在|倒带'),
    re.compile('|'.join(PATTERNS[1])+r'|邻|格|正上|正下|点上|落点|交点|着点|均值|平均|四角|取值'),
)
DISCARD = re.compile(r'^(?:请|这次|还)?(?:别用|不要用|不要再提|不要[“「]|不选|不考虑|排除|作废|别选|取消|忽略|跳过|放弃|别按|否决|不用[“「])|(?:不算|作废|无效|忽略|不要采用|别采纳|被否决|排除掉)$')
UNDO = re.compile(r'^(?:撤回|收回|撤销)(?:我)?(?:刚才|上|刚刚|最后)(?:那|一)?(?:条|句|次)')
HOLD = (
    re.compile(r'(?:时间|时刻|手数|局面|盘面|棋盘)(?:仍然|还是|先)?(?:保持|不变|不动|照旧|保留|沿用|照老样子)'),
    re.compile(r'(?:位置|范围|读法|取法|区域|取值)(?:仍然|还是|先)?(?:保持|不变|不动|照旧|保留|沿用|照老样子)'),
)
WIDTH = 16


def turns(word: str) -> list[str]:
    """Use public sentence boundaries only. Never split a negative clause on a comma."""
    pieces = [part.strip() for part in re.split(r'[。！？\n]+',word) if part.strip()]
    if not pieces:
        raise ValueError('Empty request')
    return pieces


def packet(word: str, raw: np.ndarray) -> np.ndarray:
    """Pack semantic and lexical vectors [2,3] each and four public control flags."""
    if raw.shape!=(2,3) or not np.isfinite(raw).all():
        raise ValueError('Two finite score triples required')
    lex = 2.*(np.eye(3)[[lexical(word,a) for a in (0,1)]]-1./3.)
    for axis,patterns in enumerate(PATTERNS):
        if not any(re.search(pat,word) for pat in patterns):
            lex[axis] = 0.
    write = [int(bool(HAS[a].search(word)) and not HOLD[a].search(word)) for a in (0,1)]
    return np.r_[center(raw).ravel(),lex.ravel(),write,
                 float(bool(DISCARD.search(word))),float(bool(UNDO.search(word)))]


class Turns:
    """One six-phase block per six turns. An undo removes a turn from both query paths."""

    def __init__(self, direct: bool=False):
        self.direct = direct
        self.blocks = []
        self.n = 0

    def push(self, x: np.ndarray) -> None:
        if x.shape!=(WIDTH,) or not np.isfinite(x).all():
            raise ValueError('Invalid turn packet')
        j = self.n%6
        if not j:
            self.blocks.append(np.zeros((6,WIDTH)))
        if self.direct:
            self.blocks[-1][j] = x
        else:
            self.blocks[-1] = Q@self.blocks[-1]+np.outer(BASIS[0],x)
        self.n += 1

    def read(self, index: int) -> np.ndarray:
        if not 0<=index<self.n:
            raise IndexError(index)
        b,j = divmod(index,6)
        age = min(6,self.n-6*b)-1-j
        return self.blocks[b][j].copy() if self.direct else BASIS[age]@self.blocks[b]

    def resolve(self, scope: bool=True) -> tuple[int,int]:
        """Read the latest applicable turn independently for each axis."""
        if not self.n:
            raise ValueError('No observation')
        if not scope:
            return self.n-1,self.n-1
        valid = []
        for i in range(self.n):
            row = self.read(i)
            if row[-1]>.5:
                if valid:
                    valid.pop()
            elif row[-2]<.5 and row[12:14].max()>.5:
                valid.append(i)
        return tuple(next((i for i in reversed(valid) if self.read(i)[12+a]>.5),0)
                     for a in (0,1))


def views(word: str, scores: dict, direct: bool=False, scope: bool=True) -> tuple:
    """Return [two axes,three classes,13 features], selected indices, memory and controls."""
    memory = Turns(direct)
    texts = turns(word)
    for text in texts:
        memory.push(packet(text,np.asarray(scores[text])))
    ids = memory.resolve(scope)
    whole = packet(word,np.asarray(scores[word]))
    x = []
    for a in range(2):
        idx = slice(3*a,3*a+3)
        lexical_idx = slice(6+3*a,9+3*a)
        first,tail,typed = [memory.read(k) for k in (0,memory.n-1,ids[a])]
        q,lex = whole[idx],whole[lexical_idx]
        f,r,t = first[idx],typed[idx],tail[idx]
        g,l,s = first[lexical_idx],typed[lexical_idx],tail[lexical_idx]
        earlier = float(ids[a]<memory.n-1)
        disagreement = float(l.max()>.5 and l.argmax()!=q.argmax())
        # Shared across both axes. No template number, enrollment order or target is passed.
        x.append(np.stack((q,r,l,lex,f,g,t,s,earlier*q,earlier*r,earlier*l,
                           disagreement*r,disagreement*l),axis=-1))
    # Eliminate roundoff differences between direct and rotated features before ranking.
    return np.round(x,10),ids,len(memory.blocks)*6*WIDTH*8


def ablate(x: np.ndarray, mode: str) -> np.ndarray:
    y = x.copy()
    if mode=='no_lex':
        y[...,[2,3,5,7,10,12]] = 0.
        y[...,[11,12]] = 0.
    if mode=='no_qwen':
        y[...,[0,1,4,6,8,9,11]] = 0.
        y[...,0] = x[...,3]
        y[...,12] = 0.
    return y


def predict(word: str, scores: dict, weight: np.ndarray) -> tuple[int,int]:
    """Production route using [13] stored readout, no teacher or task identifier."""
    if weight.shape!=(13,) or not np.isfinite(weight).all():
        raise ValueError('Invalid weight')
    x,_,_ = views(word,scores)
    return tuple(int(i) for i in np.argmax(x@weight,axis=1))
