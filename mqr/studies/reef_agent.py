"""Personalize previously unseen time requests from singletons in paid Go histories."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import H, single
from mqr.studies.dune_early import Early

ARMS = ('metric','plain','shuffle','frozen','late_metric','queue','table')
DIM = 1024


def base_scores(p: np.ndarray) -> np.ndarray:
    """Return four zero-mean scores. Initial softmax matches the smoothed E28 prior."""
    v = np.log(.98*p+.005)/5
    return v-v.mean()


def probabilities(values: np.ndarray) -> np.ndarray:
    z = np.exp(5*(values-values.max()))
    return z/z.sum()


def geometry(keys: np.ndarray, labels: np.ndarray, mode: str) -> np.ndarray:
    """[r,d] past class contrasts. M = I + 8 U^T U, never use the new answer."""
    if mode in ('plain','frozen') or len(labels)<2:
        return np.empty((0,keys.shape[1]))
    if mode=='shuffle':
        labels = np.random.default_rng(290000+len(labels)).permutation(labels)
    means = np.array([keys[labels==i].mean(0) for i in np.unique(labels)])
    rows = means-means.mean(0)
    return rows/np.sqrt((rows*rows).sum(1,keepdims=True)+.01)


def direction(keys: np.ndarray, x: np.ndarray, u: np.ndarray, rho: float) -> np.ndarray:
    """Return Cx in d dimensions. Solve in the space of anchors, never invert d x d."""
    if rho<=0 or not np.isfinite(rho):
        raise ValueError('Need a strictly positive private scale')
    v = x + 8*(x @ u.T) @ u
    if not len(keys):
        return v
    lifted = keys + (8*(keys @ u.T)) @ u
    gram = lifted @ keys.T
    gram.flat[::len(keys)+1] += rho
    return v - np.linalg.solve(gram,keys @ v) @ lifted


class Readout:
    """Constrained four-way predictor with one private axis per verified request."""

    def __init__(self, mode: str, rho: float=.5):
        if mode not in ('metric','shuffle','plain','frozen') or not 0<rho<np.inf:
            raise ValueError('Invalid metric or private scale')
        self.mode,self.rho = mode,rho
        self.keys = np.empty((0,DIM))
        self.labels = np.empty(0,dtype=np.int64)
        self.base = np.empty((0,4))
        self.shared = np.zeros((DIM,4))
        self.private = np.empty((0,4))
        self.drift = self.path = self.last = 0.
        self.prior = None

    def predict(self, cue: Cue) -> np.ndarray:
        """Raw semantic prediction at an unregistered cue, with no private coordinate."""
        return probabilities(base_scores(cue.options)+cue.vector @ self.shared)

    def prepare(self, x: np.ndarray, h: int) -> tuple:
        """Return the constrained correction, before committing any new parameter."""
        if self.prior is None or not 0<=h<4 or x.shape!=(DIM,) or not np.isfinite(x).all():
            raise ValueError('Incomplete correction')
        y = np.eye(4)[h]-self.prior-x @ self.shared
        u = geometry(self.keys,self.labels,self.mode)
        z = direction(self.keys,x,u,self.rho)
        denom = self.rho + x @ z
        if not np.isfinite(denom) or denom < self.rho-1e-9:
            raise ArithmeticError('Degenerate protected step')
        if self.mode=='frozen':
            z = np.zeros_like(z)
            denom = self.rho
        dw = np.outer(z,y/denom)
        db = np.vstack([-self.keys @ dw/np.sqrt(self.rho),np.sqrt(self.rho)*y/denom])
        return x.copy(),h,self.prior.copy(),dw,db

    def commit(self, candidate: tuple) -> None:
        """Apply once after checking every exact response against its declared target."""
        x,h,b,dw,db = candidate
        keys = np.vstack([self.keys,x])
        labels = np.append(self.labels,h)
        prior = np.vstack([self.base,b])
        private = np.vstack([self.private,np.zeros(4)])+db
        w = self.shared+dw
        err = float(np.abs(prior + keys @ w + private*np.sqrt(self.rho)-np.eye(4)[labels]).max())
        if not np.isfinite(err) or err>1e-8:
            raise ArithmeticError('Failed old responses or current correction')
        self.keys,self.labels,self.base,self.private = keys,labels,prior,private
        self.shared = w
        self.last = float(np.sqrt((dw*dw).sum()+(db*db).sum()))
        self.path += self.last
        self.drift = max(self.drift,err)

    def size(self) -> int:
        return sum(a.nbytes for a in (self.keys,self.labels,self.base,self.shared,self.private))


class Student(Early):
    """Learn only after observed feedback. Uncertain semantic scores cannot prune options."""

    def __init__(self, name: str='metric'):
        if name not in ARMS:
            raise ValueError(name)
        super().__init__('half')
        self.name = name
        if name in ('queue','table'):
            self.arm = name
            self.state.queue = name=='queue'
        self.index = {}
        self.memory = Readout(name if name in ('plain','shuffle','frozen') else 'metric')

    def _key(self, cue: Cue) -> int | None:
        token = cue.vector.tobytes()
        if token not in self.index:
            return None
        if self.arm=='table':
            return self.words[token]
        m = self.memory
        i = self.index[token]
        scores = m.base[i]+cue.vector @ m.shared + m.private[i]*np.sqrt(m.rho)
        return int(scores.argmax())

    def _proposal(self, u: str, v: str, cue: Cue) -> tuple:
        mask,p,path,mix = super()._proposal(u,v,cue)
        if cue.vector.tobytes() not in self.index:
            p = np.outer(self.memory.predict(cue),p.reshape(4,8).sum(0)).ravel()
        return mask,p,path,mix

    def finish(self) -> None:
        """A singleton lag is necessary to authorize the supervised correction."""
        if not self.current or self.pending:
            raise ValueError('Need a settled lesson')
        cue = self.current[2]
        token = cue.vector.tobytes()
        n = len(self.index)
        new = self.paid and single(self.mask,H) is not None and token not in self.index
        self.memory.prior = base_scores(cue.options)
        self.memory.last = 0.
        super().finish()
        if new:
            # The direct lookup control also learns a continuous prior on unseen sentences.
            if self.arm=='table':
                self.memory.commit(self.memory.prepare(cue.vector,self.words[token]))
            self.index[next(reversed(self.words))] = n
        self.memory.prior = None
        assert len(self.index)==len(self.words)==len(self.memory.labels)

    def payload(self) -> int:
        """Count the cue bytes in words once. Indices share the key byte strings."""
        return super().payload()+8*len(self.index)
