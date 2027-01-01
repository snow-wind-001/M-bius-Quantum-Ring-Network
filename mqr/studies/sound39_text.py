"""E39. A two-write Chinese instruction reader with two three-way outputs."""
from __future__ import annotations

import re

import numpy as np


NEGATIVE = re.compile('别用|不要|不选|无效|排除|作废|放弃|别选|取消')
CORRECTION = re.compile('改口|更正|最终|改成|改一下|改主意|说错|真正|最后请|选的是')
AFFIRM = re.compile('我要|我选|请|帮我|决定|定为|麻烦')
KEEP = (re.compile('时间.{0,2}(?:照旧|保留)'),re.compile('位置.{0,2}(?:照旧|保留)'))
PATTERNS = (
    ('目前|眼前|现在|当前|最新|刚落完|当下|眼下|此刻|此时|不退|不用悔|别撤|不要退',
     '四(?:手|着|步)|4(?:手|着|步)|各悔两手','八(?:手|着|步)|8(?:手|着|步)|各悔四手'),
    ('本点|自己|自身|本身|交叉点|脚下|一点|这一格|中心|那一个交点',
     '横竖|十字|共线|共边|正向|上下左右|正北|水平|纵向|正上',
     '斜|对角|东北|共角'),
)
DIM = 13
MODES = ('online','unprotected','same','full','direct','no_cue','no_qwen','whole')


def lexical(word: str,axis: int) -> int:
    """Last explicit positive mention. Include local two- or four-per-player conversion."""
    # Treat each player's number as one group rather than a new literal total.
    text = word.replace('各悔两手','退掉四手').replace('各悔四手','退掉八手')
    mentions = [(m.start(),k) for k,pattern in enumerate(PATTERNS[axis]) for m in re.finditer(pattern,text)]
    return max(mentions)[1] if mentions else 0


def center(raw: np.ndarray) -> np.ndarray:
    """Map logits to a centered three-score vector without changing its winner."""
    y = raw-raw.mean(axis=-1,keepdims=True)
    return y/np.sqrt(1.+np.mean(y*y,axis=-1,keepdims=True))


def store(first: np.ndarray,last: np.ndarray) -> tuple:
    """Each sentence writes three scores. Q(x,y)=(-y,x), read after two writes."""
    h = np.zeros((2,3))
    for v in (first,last):
        h = np.stack((-h[1],h[0]))
        h[0] += v
    return h[1],h[0]


def design(words: tuple,raw: np.ndarray,axis: int,mode: str) -> np.ndarray:
    """Construct [three candidates, thirteen shared coefficients], label blind."""
    if raw.shape!=(3,3) or not np.isfinite(raw).all() or axis not in (0,1):
        raise ValueError('Three finite views expected')
    if mode=='no_qwen':
        raw = 4.*np.eye(3)[[lexical(w,axis) for w in words]]
    whole,first,last = center(raw)
    if mode!='direct':
        first,last = store(first,last)
    x = np.zeros((3,DIM))
    x[:,0] = whole
    if mode=='whole':
        return x
    x[:,1:3] = np.stack((first,last),axis=1)
    if mode=='no_cue':
        return x
    _,a,b = words
    neg_a,neg_b = bool(NEGATIVE.search(a)),bool(NEGATIVE.search(b))
    revise = bool(CORRECTION.search(b))
    fixed = bool(KEEP[axis].search(b))
    x[:,3:] = np.stack((neg_a*first,neg_b*last,neg_a*last,neg_b*first,revise*last,revise*first,
                        fixed*first,fixed*last,bool(AFFIRM.search(a))*first,bool(AFFIRM.search(b))*last),1)
    return x


def chosen_clause(words: tuple,axis: int) -> int:
    """Fixed, label-free editing rule. Return the selected view index."""
    _,first,last = words
    if first==last:
        return 0
    if KEEP[axis].search(last) or NEGATIVE.search(last):
        return 1
    return 2


class Reader:
    """Paid-label-only constrained prefix fit for one of the two axes."""

    def __init__(self,mode: str='online') -> None:
        if mode not in MODES:
            raise ValueError('Unknown mode')
        self.mode = mode
        self.w = np.eye(DIM)[0]
        self.h = 3.*np.eye(DIM)
        self.b = 3.*self.w
        self.anchors = []
        self.queue = []
        self.pending = None
        self.count = 0

    def decide(self,x: np.ndarray,force: bool|None=None) -> tuple:
        if self.pending is not None:
            raise RuntimeError('Unsettled receipt')
        if x.shape!=(3,DIM) or not np.isfinite(x).all():
            raise ValueError('Expected finite shared feature matrix')
        score = x@self.w
        top = np.sort(score)
        ask = self.mode=='full' or top[-1]-top[-2]<.85
        buy = bool(ask if force is None else force)
        if buy:
            self.pending = x.copy()
        return int(score.argmax()),buy

    def pay(self,index: int) -> dict:
        if self.pending is None or index not in (0,1,2):
            raise RuntimeError('Invalid payment')
        x = self.pending
        self.pending = None
        self.count += 1
        self.h += x.T@x
        self.b += x.T@(2.*(np.eye(3)[index]-1./3))
        delta = np.linalg.solve(self.h,self.b)-self.w
        alpha = 1.
        for z,floor in self.anchors:
            q = z@delta
            unsafe = q<0
            if unsafe.any():
                upper = ((z@self.w-floor)[unsafe]/(-q[unsafe])).min()
                alpha = max(0.,min(alpha,float(upper)))
        self.w += alpha*delta
        slack = min([float((z@self.w-floor).min()) for z,floor in self.anchors]+[0.])
        if slack < -1.e-9:
            raise ArithmeticError('Old decision violated')
        if self.mode not in ('unprotected','same'):
            self.queue.append(x[index]-x[np.arange(3)!=index])
        return dict(step=float(np.linalg.norm(alpha*delta)),scale=alpha,slack=slack)

    def seal(self) -> None:
        if self.pending is not None:
            raise RuntimeError('Missing answer')
        valid = [(float((z@self.w).min()),z) for z in self.queue if (z@self.w).min()>1.e-9]
        if valid:
            _,z = min(valid,key=lambda pair:pair[0])
            self.anchors.append((z,.5*(z@self.w)))
        self.queue.clear()

    @property
    def payload(self) -> int:
        return (self.w.nbytes+self.h.nbytes+self.b.nbytes+
                sum(z.nbytes+m.nbytes for z,m in self.anchors)+sum(z.nbytes for z in self.queue)+
                (0 if self.pending is None else self.pending.nbytes))
