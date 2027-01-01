"""E45 extension. Infer time, scope and sign together from each paid Go comparison."""
from __future__ import annotations

import numpy as np

from mqr.studies.cove_student import BASIS, Q
from mqr.studies.crossing42_student import L, R, gain, probability, require
from mqr.studies.strait41_alias import UNIFORM

ARMS = ('hard','reset','alias','both')
WIDTH = 23


def language_prior(scores: np.ndarray, hard: bool) -> np.ndarray:
    """Map three public language logits to a scope prior. No answer is supplied."""
    require(scores.shape == (3,) and np.isfinite(scores).all(), 'bad logits')
    if hard:
        return np.eye(3)[scores.argmax()]
    mass = np.exp(scores-scores.max())
    return mass/mass.sum()


def utilities(delta: np.ndarray, post: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """[M,9] gap menu. Compare expected value on the other M-1 questions."""
    n = len(delta)
    require(delta.shape==(n,9) and n>1 and post.shape==(18,) and tie.shape==(n,)
            and post.min()>=0 and abs(post.sum()-1.)<1.e-10, 'invalid hypothesis')
    q = probability(delta)
    def predict(p):
        v = (p[...,:9]-p[...,9:]) @ delta.T
        return np.where(np.abs(v)<=1.e-12,tie,v>0.)
    old = predict(post).astype(float)
    improvements = np.zeros((n,n))
    for reply in (q,1.-q):
        mass = post*reply
        action = predict(mass/mass.sum(1,keepdims=True))
        improvements += (action-old)*(mass@(2*q-1.).T)
    np.fill_diagonal(improvements,0.)
    return improvements.sum(1)/(n-1)+.02*gain(delta,post)


class Fusion:
    """One current [2,3,3] posterior and six-slot protected [6,23] blocks."""

    def __init__(self, mode: str, direct: bool=False):
        require(mode in ARMS,'invalid mode')
        self.mode, self.direct = mode, direct
        self.aliases: list[tuple[str,str]] = []
        self.latest: tuple[dict,dict] = ({},{})
        self.blocks: list[np.ndarray] = []
        self.active = None
        self.peak = 0
        self.checks = 0
        self.worst = 0.

    def memory(self) -> int:
        size = sum(b.nbytes for b in self.blocks)
        if self.active is not None:
            size += self.post.nbytes+sum(c.nbytes for c in self.cards)
        self.peak = max(self.peak,size)
        return size

    def read(self, j: int) -> np.ndarray:
        require(0 <= j < len(self.aliases), 'unsealed lesson')
        b,k = divmod(j,6)
        block = self.blocks[b]
        if self.direct:
            return block[k].copy()
        age = min(len(self.aliases)-6*b,6)-k-1
        return BASIS[age]@block

    def recall(self, j: int) -> np.ndarray:
        return self.read(j)[:9]

    def prior(self, key: str, axis: int, start: np.ndarray) -> np.ndarray:
        if key not in self.latest[axis]:
            return start
        if self.mode=='reset' or (axis==1 and self.mode!='both'):
            return start
        row = self.read(self.latest[axis][key])
        a,b = row[9+2*axis:11+2*axis]
        previous = np.array([a,b,1.-a-b])
        require(previous.min() >= -1.e-10, 'broken archive')
        previous = np.maximum(previous,0.)
        return .95*previous/previous.sum()+.05*start

    def begin(self, name: str, word: str, scores: np.ndarray) -> None:
        require(self.active is None and name and word, 'invalid lesson')
        time = self.prior(name,0,UNIFORM)
        scope = self.prior(word,1,language_prior(scores,self.mode=='hard'))
        self.active = (name,word)
        self.post = .5*np.tile(np.outer(time,scope).ravel(),2)
        self.count, self.cards = 0,[]
        self.memory()

    @property
    def p(self) -> np.ndarray:
        return self.post[:9]-self.post[9:]

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        require(x.shape==(16,9) and len(set(pts))==len(pts)==16 and np.isfinite(x).all(),
                'bad candidate grid')
        k,fee,value = 0,False,0.
        if review is None:
            require(self.active is not None and self.count<8,'outside class')
            self.count += 1
            w = self.p
            fee = len(self.cards)<4 and (not self.cards or round(float(self.post.max()),12)<.80)
            if fee:
                p = np.asarray(pts)
                scores = utilities(x[R]-x[L],self.post,p[R]<p[L])
                k = int(scores.round(10).argmax())
                value = float(scores[k])
        else:
            require(self.active is None, 'review is read-only')
            w = self.recall(review)
        a,b = int(L[k]),int(R[k])
        gap = (x[b]-x[a])@w
        action = int(gap>1.e-12 or (abs(gap)<=1.e-12 and pts[b]<pts[a]))
        return [a,b],action,fee,value

    def update(self, delta: np.ndarray, answer: int) -> list:
        require(self.active is not None and len(self.cards)<4 and answer in (0,1)
                and delta.shape==(9,) and np.isfinite(delta).all(),'bad teaching receipt')
        z = (2*answer-1)*delta
        before = self.post
        mass = before*probability(z)
        self.post = mass/mass.sum()
        self.cards.append(z)
        self.memory()
        return [float(np.linalg.norm(self.post-before)),1.,0]

    def seal(self) -> None:
        require(self.active is not None and self.cards, 'no teaching')
        bank = self.post.reshape(2,3,3)
        clock,zone = bank.sum((0,2)),bank.sum((0,1))
        proofs = [z for z in self.cards if z@self.p>2.e-9]
        normal = min(proofs,key=lambda z:round(float(z@self.p),10)) if proofs else np.zeros(9)
        value = np.r_[self.p,clock[:2],zone[:2],normal,float(normal@self.p)]
        n = len(self.aliases)
        k = n%6
        block = self.blocks[-1] if k else np.zeros((6,WIDTH))
        if self.direct:
            candidate = block.copy()
            candidate[k] = value
        else:
            candidate = Q@block+np.outer(BASIS[0],value)
        # Validate every touched old packet and the new one before publication.
        for j in range(k+1):
            row = candidate[j] if self.direct else BASIS[k-j]@candidate
            expected = value if j==k else self.read(n-k+j)
            err = float(np.max(np.abs(row-expected)))
            require(err<1.e-10 and abs(row[:9]@row[13:22]-row[-1])<1.e-10, 'unsafe write')
            self.worst = max(self.worst,err)
            self.checks += 1
        if k:
            self.blocks[-1] = candidate
        else:
            self.blocks.append(candidate)
        for table,key in zip(self.latest,self.active,strict=True):
            table[key] = n
        self.aliases.append(self.active)
        self.memory()
        self.active = None
        del self.cards,self.post
