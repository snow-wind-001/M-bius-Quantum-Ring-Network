"""E39. Four public ownership approximations calibrated only on paid answers."""
from __future__ import annotations

import numpy as np

from mqr.studies.estuary38_general import Adaptive, SCALE
from mqr.studies.estuary38_student import (
    AVERAGE, DIAG, GRID, HYP, KERNEL, L, R, SnapshotRing, likelihood, require,
)
from mqr.studies.sound39_risk import gains

ARMS = ('base','field','risk','bank','solo')
RISK_PRICE = 0.00738008079812636


def maps_for(board) -> np.ndarray:
    """Public board -> [100,4] point control candidates. Positive means black."""
    b = np.asarray(board.board,dtype=float)
    occupied = np.abs(b)
    base = np.tanh(1.15*b + 1.5*(KERNEL[2]@b)/(1.+KERNEL[2]@occupied))
    alive = b.copy()
    visited = set()
    for i in np.flatnonzero(b):
        if i not in visited:
            group,libs = board._group_and_liberties(board.board,int(i))
            visited.update(group)
            alive[list(group)] *= min(1.,len(libs)/3.)
    empty = 1.-occupied
    # Preserve the living groups as boundary values of an empty-point diffusion.
    wave = alive
    for _ in range(8):
        wave = alive + empty*(AVERAGE@wave)
    kernel = KERNEL[[1,2,3,4]]
    field = (kernel@alive)/(.75+kernel@occupied)
    narrow = np.tanh(1.35*alive + 1.35*field[0]+.35*field[1])
    spread = np.tanh(1.1*alive + .85*field[1]+.75*field[2]+.4*field[3])
    local = np.tanh(1.3*wave + .35*field[1])
    return np.column_stack([base,narrow,spread,local])


def menu_data(ring: SnapshotRing, query: tuple, pts: list) -> np.ndarray:
    """[16,6], coordinates followed by four candidate fields before utility scaling."""
    lag,j = query
    require(len(pts)==len(set(pts))==16 and j in (0,1,2),'menu')
    board,_ = ring.read(lag)
    maps = maps_for(board)
    if j:
        maps = (AVERAGE if j==1 else DIAG) @ maps
    return np.column_stack([GRID[pts],.9*maps[pts]])


def transform(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Reduce a [..,6] array to E38C features. The learner subsequently scales by [1,1,2]."""
    return np.concatenate((x[...,:2],(x[...,2:]@weights)[...,None]),axis=-1)


class Pupil(Adaptive):
    """Log-evidence calibration uses per-map private filters and a course-frozen encoder."""

    def __init__(self, arm: str='bank', direct: bool=False):
        require(arm in (*ARMS,'static','free','axis_only','map_only'),'arm')
        self.arm = arm
        self.adapt_map = arm not in ('base','risk','static','axis_only')
        self.risk = arm not in ('base','field')
        self.maps = {}
        self.logits = np.zeros(4)
        super().__init__('solo' if arm in ('solo','map_only') else 'free' if arm=='free' else 'bank',direct)

    def memory(self) -> int:
        size = super().memory()+self.logits.nbytes+sum(x.nbytes for x in self.maps.values())
        if hasattr(self,'joint'):
            size += self.joint.nbytes
        self.peak = max(self.peak,size)
        return size

    def begin(self, key: tuple) -> None:
        super().begin(key)
        if self.arm=='solo':
            self.logits.fill(0.)
        if self.arm in ('base','risk'):
            weights = np.array([1.,0.,0.,0.])
        else:
            w = np.exp(self.logits-self.logits.max())
            weights = .9*w/w.sum()+.025
        self.maps[key] = weights
        if self.adapt_map:
            self.joint = np.tile(self.p @ self.cond,(4,1))
        self.memory()

    def select(self, x: np.ndarray, key: tuple | None=None) -> int:
        """Choose first or second point, with no access to evaluation answers."""
        w = self.mean() if key is None else self.recall(key)
        y = transform(x,self.maps[self.key if key is None else key])*SCALE
        return int((y[1]-y[0])@w>1.e-12)

    def choose(self, x: np.ndarray, pts: list, review: tuple | None=None) -> tuple:
        require(x.shape==(16,6) and np.isfinite(x).all() and len(set(pts))==len(pts)==16,'menu')
        y = transform(x,self.maps[self.key if review is None else review])
        if review is not None or not self.risk:
            return super().choose(y,pts,review)
        data = y*SCALE
        scores = gains(data,self.p@self.cond)
        k = int(np.argmax(np.round(scores,11)))
        score = float(scores[k])
        buy = score>=RISK_PRICE
        i,j = (int(L[k]),int(R[k])) if buy else (0,1)
        return [i,j],int((data[j]-data[i])@self.mean()>1.e-12),buy,score

    def update(self, delta: np.ndarray, bit: int) -> list:
        require(delta.shape==(6,) and np.isfinite(delta).all() and type(bit) is int
                and bit in (0,1) and self.key is not None,'feedback')
        step = super().update(transform(delta,self.maps[self.key]),bit)
        if self.adapt_map:
            z = np.column_stack([np.tile(delta[:2],(4,1)),2.*delta[2:]])
            post = self.joint*likelihood((2*bit-1)*z)
            evidence = post.sum(1)
            require(evidence.min()>0.,'impossible feedback')
            self.joint = post/evidence[:,None]
            self.logits += .5*np.log(evidence)
            self.logits -= self.logits.max()
        return step

    def seal(self) -> float:
        margin = super().seal()
        if self.adapt_map:
            del self.joint
        return margin
