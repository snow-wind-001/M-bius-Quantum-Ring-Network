"""E46. Test the old meaning of a name with the answers from this lesson."""
from __future__ import annotations

import numpy as np

from mqr.studies.soundings45_fusion import (
    Fusion, L, R, UNIFORM, probability, require, utilities,
)

MODES = ('switch', 'fixed', 'reset', 'blend', 'shuffle')
MIX = np.array([.60, .25, .15])


def infer(options: np.ndarray, scope: np.ndarray, prior: np.ndarray,
          cards: list[np.ndarray], sharpen: bool) -> tuple[np.ndarray, np.ndarray]:
    """Three [time=3] priors and signed [9] replies -> [18] belief, [3] credit.

    Conditional likelihoods for the same hidden sign multiply. Only route
    evidence is optionally squared. Each within-route update uses each bit once.
    """
    require(options.shape==(3,3) and scope.shape==prior.shape==(3,) and len(cards)<=4,
            'invalid source list')
    bases = .5*np.tile((options[:,:,None]*scope).reshape(3,9),(1,2))
    for signed in cards:
        bases *= probability(signed)
    score = bases.sum(1)
    require(np.all(score>0.), 'empty likelihood')
    w = prior*score
    if sharpen:
        w *= score
    w /= w.sum()
    return (w/score)@bases, w


class Student(Fusion):
    """Six-slot orthogonal storage. No hidden task id, phase or switch flag."""

    def __init__(self, mode: str = 'switch', direct: bool = False):
        require(mode in MODES, 'unknown mode')
        super().__init__('reset' if mode=='reset' else 'both',direct)
        self.mode = mode
        self.route = self.source_prior()

    def source_prior(self) -> np.ndarray:
        if self.mode=='reset':
            return np.array([0.,0.,1.])
        if self.mode=='fixed':
            return np.array([1.,0.,0.])
        return MIX.copy()

    def confidence(self) -> np.ndarray:
        """Descriptive source weights, not calibrated switch probabilities."""
        return self.route.copy()

    def options(self, key: str) -> np.ndarray:
        """Decode recent, older, and fresh clock priors from sealed slots."""
        ids = [i for i,(name,_) in enumerate(self.aliases) if name==key]
        rows = np.tile(UNIFORM,(3,1))
        if ids and self.mode!='reset':
            def read_time(i):
                a,b = self.read(i)[9:11]
                q = np.array([a,b,1.-a-b])
                require(q.min()>-1.e-10,'invalid time archive')
                q = np.maximum(q,0.)
                return .95*q/q.sum()+.05*UNIFORM
            rows[0] = read_time(ids[-1])
            if len(ids)>1:
                rows[1] = sum(read_time(i) for i in ids[:-1])/(len(ids)-1)
        if self.mode=='shuffle':
            rows[:2] = np.roll(rows[:2],1,axis=1)
        return rows

    def prior(self, key: str, axis: int, start: np.ndarray) -> np.ndarray:
        if axis==0:
            return self.source_prior() @ self.options(key)
        # All experienced arms learn the exact clause in the same way.
        if self.mode=='reset' or key not in self.latest[1]:
            return start
        a,b = self.read(self.latest[1][key])[11:13]
        q = np.array([a,b,1.-a-b])
        require(q.min()>-1.e-10,'invalid scope archive')
        q = np.maximum(q,0.)
        return .95*q/q.sum()+.05*start

    def begin(self, name: str, word: str, scores: np.ndarray) -> None:
        require(self.active is None, 'unfinished lesson')
        self.route = self.source_prior()
        super().begin(name,word,scores)
        self.zone = self.post.reshape(2,3,3).sum((0,1))
        self.memory()

    def memory(self) -> int:
        """Resident numeric arrays in bytes. Temporary likelihood work is separate."""
        size = super().memory()+self.route.nbytes
        if self.active is not None and hasattr(self,'zone'):
            size += self.zone.nbytes
        self.peak = max(self.peak,size)
        return size

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        """Buy at least two replies if offered, then keep the E45 stopping rule."""
        if review is not None or self.active is None or len(self.cards)!=1:
            return super().choose(x,pts,review)
        require(x.shape==(16,9) and len(set(pts))==16 and np.isfinite(x).all()
                and self.count<8,'bad menu')
        self.count += 1
        p = np.asarray(pts)
        scores = utilities(x[R]-x[L],self.post,p[R]<p[L])
        k = int(scores.round(10).argmax())
        a,b = int(L[k]),int(R[k])
        gap = (x[b]-x[a])@self.p
        action = int(gap>1.e-12 or (abs(gap)<=1.e-12 and pts[b]<pts[a]))
        return [a,b],action,True,float(scores[k])

    def update(self, delta: np.ndarray, answer: int) -> list:
        """Update current belief from a committed [9] gap and a single paid bit."""
        require(self.active is not None and len(self.cards)<4 and answer in (0,1)
                and delta.shape==(9,) and np.isfinite(delta).all(),'bad receipt')
        cards = self.cards+[(2*answer-1)*delta]
        post,route = infer(self.options(self.active[0]), self.zone, self.source_prior(),
                           cards,self.mode in ('switch','shuffle'))
        require(np.isfinite(post).all() and post.min()>=0. and abs(post.sum()-1)<1.e-10,
                'invalid posterior')
        step = float(np.linalg.norm(post-self.post))
        self.post,self.route,self.cards = post,route,cards
        self.memory()
        return [step,1.,0]

    def seal(self) -> None:
        super().seal()
        del self.zone
