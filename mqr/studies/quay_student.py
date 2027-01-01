"""Disentangle transfer evidence for two components of a personalized choice."""
from __future__ import annotations

from itertools import product
from math import erfc, sqrt

import numpy as np

from mqr.studies.loom_filter import D, NOISE, WIDTH, ratio, unit
from mqr.studies.prism_model import Direction, THRESHOLD
from mqr.studies.quay_memory import Memory, LIMIT

POLICIES = ('split','coupled','cold','public','passive','packed','jointpack','nearest','small','fixed','direct')


def probabilities(t: np.ndarray) -> np.ndarray:
    """Gaussian CDF without probability clipping for acquisition."""
    return np.fromiter((.5*erfc(-a/sqrt(2.)) for a in t.flat),float,count=t.size).reshape(t.shape)


class Belief:
    """Joint Gaussian filters, one per sign pair. Zero denotes no prior on this block."""

    def __init__(self, anchors: list, mode: str):
        signs = list(product((0,1,-1),repeat=2))
        if mode in ('coupled','jointpack'):
            signs = [s for s in signs if bool(s[0])==bool(s[1])]
        self.signs = np.asarray(signs)
        self.m = np.zeros((len(signs),D))
        self.cov = np.tile(np.eye(D),(len(signs),1,1))
        for j,(v,alpha) in enumerate(anchors):
            sl = slice(j*WIDTH,(j+1)*WIDTH)
            s = self.signs[:,j]
            self.m[:,sl] = s[:,None]*sqrt(WIDTH*alpha)*v
            self.cov[s!=0,sl,sl] *= 1.-alpha
        if len(signs)==5:
            self.pi = np.array([.5]+[.125]*4)
        else:
            p = 0. if mode=='cold' else sqrt(.5)
            self.pi = np.prod(np.where(self.signs==0,1.-p,p/2.),axis=1)
        self.n = 0

    @property
    def mass(self) -> np.ndarray:
        return self.pi @ (self.signs!=0)

    def predict(self, x: np.ndarray) -> tuple:
        u = self.cov @ x
        sd = np.sqrt(u@x+NOISE**2)
        t = (self.m@x)/sd
        return np.clip(probabilities(t),.002,.998),t,u/sd[:,None]

    def value(self, contrasts: np.ndarray) -> np.ndarray:
        """Expectation of posterior mean displacement squared, for [pairs,12] options."""
        x = contrasts / np.maximum(np.linalg.norm(contrasts,axis=1,keepdims=True),1.e-14)
        u = x @ self.cov
        sd = np.sqrt((x*u).sum(axis=2)+NOISE**2)
        t = (self.m@x.T)/sd
        phi = np.exp(-.5*t*t)/sqrt(2*np.pi)
        q = self.pi[:,None]*probabilities(t)
        p = q.sum(axis=0)
        cross = q.T @ (self.m-self.pi @ self.m)
        cross += ((self.pi[:,None]*phi/sd)[:,:,None]*u).sum(axis=0)
        return (cross*cross).sum(axis=1)/np.maximum(p*(1.-p),1.e-12)

    def learn(self, stats: tuple, label: bool) -> np.ndarray:
        """Update only from a purchased question chosen before the binary label."""
        prob,t,v = stats
        sign = 1 if label else -1
        self.pi *= prob if label else 1.-prob
        self.pi /= self.pi.sum()
        z = sign*t
        r = np.fromiter((ratio(a) for a in z),float,count=len(z))
        k = r*(r+z)
        if k.min()<0. or k.max()>1.+1.e-8:
            raise ArithmeticError('Invalid Gaussian contraction')
        self.m += (sign*r)[:,None]*v
        self.cov -= (k[:,None]*v)[:,:,None]*v[:,None,:]
        self.n += 1
        return unit(self.pi @ self.m)


class Student:
    """Online prequential policy. Pay once, then update or skip. Frozen keys never buy."""

    def __init__(self, channels, addresses: dict, mode: str = 'split'):
        if mode not in POLICIES:
            raise ValueError(mode)
        self.channels = channels
        self.addresses = addresses
        self.mode = mode
        memory = {'jointpack':'packed','packed':'packed','small':'small','fixed':'fixed','nearest':'nearest'}
        self.memory = Memory(memory.get(mode,'adaptive'))
        self.axes = {}
        self.key = self.belief = self.pending = self.stage = None
        self.paid = self.turn = 0
        self.w = np.zeros(D)

    def seal(self) -> None:
        if self.pending is not None:
            raise ValueError('Unanswered comparison')
        if self.stage is not None:
            self.memory.commit(self.key,self.stage)
            for j,k in enumerate(self.key):
                idx = (j,int(self.channels[k]))
                if idx not in self.axes:
                    self.axes[idx] = Direction(self.mode=='direct')
                self.axes[idx].add(self.belief.m[0,j*WIDTH:(j+1)*WIDTH], self.belief.mass[j])
        self.key = self.stage = self.belief = None
        self.w = np.zeros(D)
        self.turn = 0

    def listen(self, key: tuple) -> bool:
        if self.pending is not None:
            raise ValueError('Unanswered comparison')
        if self.key==key:
            return self.belief is not None
        if len(key)!=2 or key not in self.addresses:
            raise ValueError('Unencoded key')
        if key not in self.memory.keys and len(self.memory.keys)+int(self.stage is not None)>=LIMIT:
            raise ValueError('Lesson registry full')
        self.seal()
        self.key = key
        if key in self.memory.keys:
            self.w = self.memory.read([key],self.addresses)[0]
            return False
        anchors = []
        for j,k in enumerate(key):
            channel = int(self.channels[k])
            v,alpha = self.axes.get((j,channel),Direction()).estimate(channel)
            anchors.append((np.eye(WIDTH)[channel] if self.mode=='public' else v,alpha))
        self.belief = Belief(anchors,self.mode)
        return True

    def propose(self, delta: np.ndarray, *, force: bool = False) -> tuple:
        """Return actual action, purchase. Neither is affected by redirecting the comparison."""
        if self.pending is not None or self.key is None:
            raise ValueError('Begin a lesson and finish previous requests')
        if delta.shape!=(D,) or not np.isfinite(delta).all():
            raise ValueError('Expected finite [12] contrast')
        choice = int(self.w @ delta>0.)
        ask = False
        stats = None
        if self.belief is not None:
            stats = self.belief.predict(unit(delta))
            p = float(self.belief.pi @ stats[0])
            ask = bool(force or self.turn<4 or min(p,1.-p)>=THRESHOLD)
        self.pending = (ask,stats)
        return choice,ask

    def design(self, contrasts: np.ndarray) -> int:
        if self.pending is None or not self.pending[0] or self.belief.n>=12:
            raise ValueError('No active design opportunity')
        if contrasts.ndim!=2 or contrasts.shape[1]!=D or not np.isfinite(contrasts).all():
            raise ValueError('Expected finite [pairs,12] observations')
        index = int(self.belief.value(contrasts).argmax())
        self.pending = True,self.belief.predict(unit(contrasts[index]))
        return index

    def settle(self, second: bool | None) -> float:
        """True always means teacher prefers second point of the displayed comparison."""
        if self.pending is None:
            raise ValueError('No pending action')
        ask,stats = self.pending
        if second is not None and (not ask or type(second) is not bool):
            raise ValueError('Unrequested or invalid label')
        self.pending = None
        self.turn += 1
        if second is None:
            return 0.
        target = self.belief.learn(stats,second)
        self.stage = self.memory.preview(target)
        step = float(np.linalg.norm(self.stage.value-self.w))
        self.w = self.stage.value
        self.paid += 1
        return step
