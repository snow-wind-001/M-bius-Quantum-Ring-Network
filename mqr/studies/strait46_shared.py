"""A 126-parameter behavior map. Archived constraints are unavailable to prediction."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from mqr.studies.cove_student import BASIS, Q
from mqr.studies.strait46_guard import proposal, TOL

WIDTH = 14
DIM = 9
SIZE = WIDTH+DIM+1
FIELDS = ('step','radius','conflict','failed','fallback','iterations','loss','floor','slack','anchors')


def key(alias: int, scope: int, lesson: int | None) -> np.ndarray:
    """Two one-hot public inputs and four harmonics make a unit [14] key."""
    if alias not in range(3) or scope not in range(3) or (lesson is not None and lesson not in range(1,28)):
        raise ValueError('unknown address')
    index = 3*alias+scope+1 if lesson is None else lesson
    angle = (2*np.pi*index/29)*np.arange(1,5)
    return np.r_[np.eye(3)[alias],np.eye(3)[scope],.5*np.cos(angle),.5*np.sin(angle)]/np.sqrt(3.)


def lattice(value: np.ndarray) -> np.ndarray:
    return np.ldexp(np.rint(np.ldexp(value,43)),-43)


class SharedMap:
    """One W [9,14], one verified record per lesson, and no prior predictions."""

    def __init__(self, mode: str, correction: Callable, direct: bool=False):
        if mode not in ('plain','replay','preserve'):
            raise ValueError(mode)
        self.mode = mode
        self.correction = correction
        self.direct = direct
        self.theta = np.zeros(DIM*WIDTH)
        self.blocks: list[np.ndarray] = []
        self.count = 0

    def predict(self, x: np.ndarray) -> np.ndarray:
        """[14] -> [9], with no access to memory or past outcomes."""
        return self.theta.reshape(DIM,WIDTH)@x

    def rows(self) -> np.ndarray:
        if not self.count:
            return np.empty((0,SIZE))
        values = []
        for i,block in enumerate(self.blocks):
            n = min(6,self.count-6*i)
            values.append(block[:n] if self.direct else BASIS[:n][::-1]@block)
        return lattice(np.vstack(values))

    def seal(self, x: np.ndarray, evidence: list[np.ndarray]) -> np.ndarray:
        """Archive the weakest positive unit contrast. Return the unrounded audit record."""
        w = self.predict(x)
        normals = [v/np.linalg.norm(v) for v in evidence if np.linalg.norm(v)>TOL]
        candidates = [v for v in normals if v@w>1.e-7]
        v = min(candidates,key=lambda z:round(float(z@w),10)) if candidates else np.zeros(DIM)
        raw = np.r_[x,v,v@w]
        old = self.rows()
        k = self.count%6
        block = self.blocks[-1] if k else np.zeros((6,SIZE))
        target = lattice(raw)
        if self.direct:
            new = block.copy()
            new[k] = target
        else:
            new = Q@block+np.outer(BASIS[0],target)
        rows = new[:k+1] if self.direct else BASIS[:k+1][::-1]@new
        if not np.array_equal(lattice(rows),np.vstack((old[self.count-k:],target))):
            raise ValueError('unsafe archive write')
        if k:
            self.blocks[-1] = new
        else:
            self.blocks.append(new)
        self.count += 1
        return raw

    @staticmethod
    def constraints(rows: np.ndarray) -> tuple:
        keep = rows[rows[:,-1]>0.]
        normal = keep[:,WIDTH:-1,None]*keep[:,None,:WIDTH]
        return normal.reshape(len(keep),WIDTH*DIM),keep[:,-1]

    def update(self, x: np.ndarray, target: np.ndarray) -> tuple:
        """Fit one current [9] belief under a one-step trust radius and old constraints."""
        if (x.shape!=(WIDTH,) or target.shape!=(DIM,) or not np.isfinite(target).all()
                or not np.isfinite(x).all() or abs(x@x-1.)>1.e-12):
            raise ValueError('invalid key or target')
        k = np.kron(np.eye(DIM),x)
        r = target-k@self.theta
        a,m = self.constraints(self.rows())
        radius = np.linalg.norm(r)
        direct = self.theta+k.T@r
        conflict = bool(np.any(a@direct<.75*m-TOL))
        if self.mode=='preserve':
            step,info = self.correction('preserve',self.theta,k,r,a,m)
        else:
            step,_,_ = proposal(self.mode,self.theta,k,r,a,m)
            info = dict(fallback=0,rounds=0)
        values = a@(self.theta+step)
        failed = bool(np.any(values<.75*m-1.e-9) or np.any(values<=0))
        error = np.linalg.norm(r-k@step)
        norm = np.linalg.norm(step)
        if ((self.mode=='preserve' and failed) or norm>radius+1.e-10
                or error>radius+1.e-10 or not np.isfinite(step).all()):
            raise ValueError('infeasible update')
        self.theta += step
        return (norm,radius,conflict,failed,info['fallback'],info['rounds'],error,
                np.min(values/m,initial=1.),np.min(values-.75*m,initial=0.),len(m))
