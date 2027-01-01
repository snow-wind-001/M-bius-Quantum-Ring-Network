"""Online binary policy geometry. No engine policy or reference arrives at this interface."""
from __future__ import annotations

import numpy as np

from mqr.studies.keel_agent import Delay
from mqr.studies.delta_teach import masks

STATES = np.array([[i,j] for i in (1.,-1.) for j in (1.,-1.)])
WIDTH = 8+4+2
BASE = np.eye(WIDTH)*.25


def features(stones: list, buffer: Delay, pair: list) -> np.ndarray:
    """[14] public geometry contrasts. No hidden score or target."""
    _,votes = masks(buffer.rows,pair)
    board = np.asarray(stones).reshape(10,10)
    y,x = np.indices((10,10))
    def vector(point):
        r,c = divmod(point,10)
        d = (x-c)**2+(y-r)**2
        edge = min(c,r,9-c,9-r)
        return np.array([np.sum((board==color)&(d<=radius))/np.sqrt(radius)
                         for color in (1,-1) for radius in (2,10)]+
                        [min(2,edge)*.5,((r-4.5)**2+(c-4.5)**2)/25])
    return np.concatenate((2.*votes[0]-1.,vector(pair[1])-vector(pair[0])))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1./(1.+np.exp(-np.clip(x,-30,30)))


class Course:
    """Four polarity hypotheses, each with a logistic filter on one public contrast."""
    def __init__(self, raw: np.ndarray, past=None):
        if np.shape(raw)!=(2,) or not np.isfinite(raw).all():
            raise ValueError('Two language preferences required')
        center = np.zeros(WIDTH)
        center[-2] = .4
        spread = BASE
        if past is not None:
            center = past.mass@past.w
            diff = past.w-center
            spread = .8*(np.einsum('i,ijk->jk',past.mass,past.p)+diff.T@(past.mass[:,None]*diff))+.2*BASE
        self.w = np.repeat(center[None,:],4,axis=0)
        self.p = np.repeat(spread[None,:,:],4,axis=0)
        mass = np.exp(.5*STATES@np.clip(raw,-3.,3.))
        self.mass = mass/mass.sum()
        self.paid = 0
        self.step = 0.
        self.pending = None

    def panel(self, features: np.ndarray) -> np.ndarray:
        return .5+((sigmoid(features@self.w.T)-.5)*self.mass)@STATES

    def offer(self, feature: np.ndarray, index: int, buy: bool | None) -> tuple:
        if self.pending is not None or index not in (0,1):
            raise ValueError('Unexpected offer')
        z = STATES[:,index,None]*feature
        votes = sigmoid((self.w*z).sum(1))
        value = float(self.mass@votes)
        choice = int(value>.5)
        paid = bool(self.paid<4 or abs(value-.5)<.16) if buy is None else buy
        self.pending = choice,paid,z,votes
        return choice,paid,value

    def settle(self, ok: bool | None) -> None:
        if self.pending is None:
            raise ValueError('No request')
        action,buy,z,p = self.pending
        if (buy and type(ok) is not bool) or (not buy and ok is not None):
            raise ValueError('Unpurchased feedback')
        if buy:
            y = action^int(not ok)
            g = np.einsum('ijk,ik->ij',self.p,z)
            curv = p*(1.-p)
            gain = g/(1.+curv*(g*z).sum(1))[:,None]
            step = gain*(y-p)[:,None]
            self.w += step
            self.p -= curv[:,None,None]*gain[:,:,None]*g[:,None,:]
            self.mass *= p if y else 1.-p
            self.mass /= self.mass.sum()
            self.step += float(np.linalg.norm(step))
            self.paid += 1
        self.pending = None
