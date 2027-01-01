"""Selective color writes and a compact learned semantic readout for alternating Go histories."""
from __future__ import annotations

from array import array

import numpy as np

from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import H
from mqr.studies.reef_agent import Student, Readout, direction, geometry

ARMS = ('compact','plain','shuffle','frozen','late_compact','queue','table','high','direct')
RAW = 14
UPPER = np.triu_indices(RAW)
WIDTH = RAW+len(UPPER[0])+1


def make_cue(diffs: list, prior: list) -> Cue:
    """Ten centered contrast logits, four base probabilities, interactions and bias."""
    v,p = np.asarray(diffs,dtype=float),np.asarray(prior,dtype=float)
    if (v.shape!=(10,) or p.shape!=(4,) or not np.isfinite(v).all() or
            not (p>=0).all() or not np.isclose(p.sum(),1)):
        raise ValueError('Invalid probe result')
    raw = np.concatenate([np.tanh(v/2),2*(p-.25)])
    x = np.concatenate([raw,.4*np.outer(raw,raw)[UPPER],[.65]])
    return Cue(x/np.linalg.norm(x),p)


def direct(cue: Cue) -> np.ndarray:
    """Fixed hierarchy given the meanings of each probe; no taught labels or exact answer."""
    v = np.arctanh(np.clip(.65*cue.vector[:10]/cue.vector[-1],-.99999,.99999))*2
    white,opp,long,far,recent = v.reshape(2,5).mean(0)
    # Positive logit always supports the second option.
    near_black,deep,thirty = 1/(1+np.exp(-np.array([(white+opp+recent)/3,long,far])))
    mass = np.array([(1-near_black)*(1-deep),near_black*(1-deep),deep*(1-thirty),deep*thirty])
    p = (.005+.98*cue.options)**.5*(mass*.98+.005)
    return p/p.sum()


class ShortReadout(Readout):
    """Store only the feature fingerprint and its private correction for a confirmed cue."""

    def __init__(self, mode: str):
        self.direct = mode=='direct'
        super().__init__('frozen' if self.direct else mode)
        self.keys = np.empty((0,WIDTH))
        self.shared = np.zeros((WIDTH,4))

    def predict(self, cue: Cue) -> np.ndarray:
        return direct(cue) if self.direct else super().predict(cue)

    def prepare(self, x: np.ndarray, h: int) -> tuple:
        if self.prior is None or not 0<=h<4 or x.shape!=(WIDTH,) or not np.isfinite(x).all():
            raise ValueError('Incomplete short-key correction')
        y = np.eye(4)[h]-self.prior-x @ self.shared
        u = geometry(self.keys,self.labels,self.mode)
        z = (np.zeros_like(x) if self.mode=='frozen' else direction(self.keys,x,u,self.rho))
        denom = self.rho + x @ z
        if not np.isfinite(denom) or denom < self.rho-1.e-9:
            raise ArithmeticError('Degenerate correction')
        dw = np.outer(z,y/denom)
        db = np.vstack([-self.keys @ dw/np.sqrt(self.rho),np.sqrt(self.rho)*y/denom])
        return x.copy(),h,self.prior.copy(),dw,db


class Alternating:
    """One byte per live location. Read only after an even number of alternating stones."""

    def __init__(self):
        self.resize(32)

    def resize(self, width: int) -> None:
        """A fresh board may ask for one, two, sixteen or thirty-two plies."""
        if width not in (1,2,8,16,32):
            raise ValueError('Unsupported horizon')
        self.width = 1+width//2
        self.last = array('b',[0])
        self.black = [array('b',[0])*size for size in (min(8,width//2),max(0,width//2-8)) if size]
        self.filled = self.parity = 0

    def observe(self, point: int) -> None:
        if type(point) is not int or not 0<=point<100:
            raise ValueError('Alternating non-pass placements only')
        if self.parity:
            self.last[0] = point+1
        else:
            carry = point+1
            for ring in self.black:
                tail = ring[-1]
                ring[1:] = ring[:-1]
                ring[0] = -tail
                carry,ring[0] = -ring[0],carry
        self.parity ^= 1
        self.filled = min(32,self.filled+1)

    @property
    def banks(self) -> tuple:
        """Expose a transient sparse view in full-ply coordinates at a black decision."""
        if self.parity or self.filled<32:
            raise ValueError('Cannot query before the white response')
        view = [0]*32
        view[0] = self.last[0]
        for j,p in enumerate(p for ring in self.black for p in ring):
            view[2*j+1] = p
        return (view,)


class Compact(Student):
    """The same graph and paid receipts as E29A, with smaller semantic and temporal state."""

    def __init__(self, arm: str='compact'):
        if arm not in ARMS or arm=='high':
            raise ValueError(arm)
        super().__init__(arm if arm in ('queue','table','plain','shuffle','frozen') else 'metric')
        self.name = arm
        self.memory = ShortReadout(arm if arm in ('plain','shuffle','frozen','direct') else 'metric')
        if arm!='queue':
            self.state = Alternating()

    def begin(self, u: str, v: str, cue: Cue, fixed: int | None=None) -> None:
        """Start a complete lesson without accepting a teacher address or relation."""
        if self.current or self.pending or not u or not v or u==v or fixed is not None:
            raise ValueError('Invalid course or unfinished lesson')
        if (cue.vector.shape!=(WIDTH,) or not np.isfinite(cue.vector).all() or
                abs(np.linalg.norm(cue.vector)-1)>1e-6 or cue.options.shape!=(4,) or
                not np.isclose(cue.options.sum(),1) or not np.all(cue.options>=0)):
            raise ValueError('Invalid short cue')
        self.mask,self.prior,self.path,self.mix = self._proposal(u,v,cue)
        self.current = u,v,cue
        self.fixed = None
        self.paid = self.turn = 0
        self._rank()
        p = self.prior.reshape(4,8).sum(0)
        self.audit.append((self.support(u),bool(p.max()>.5),int(p.argmax())))

    def open(self) -> None:
        if self.name=='queue':
            return super().open()
        if not self.current or self.pending or self.turn not in (0,16):
            raise ValueError('A new board requires a settled boundary')
        maximum = max(n for n,m in zip((1,2,16,32),H) if self.mask & m)
        self.state.resize(maximum)
        self.count['slots'] += self.state.width
        self.count['boards'] += 1
        self.opened = True
