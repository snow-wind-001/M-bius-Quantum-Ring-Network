"""Compact transfer statistics and frozen inference-only skills."""
from __future__ import annotations

import numpy as np

from mqr.studies.loom_balance import Mix, Posterior
from mqr.studies.loom_filter import D, WIDTH, unit


class Axis:
    """Triangular 6x6 square root of a sum of normalized, unoriented rank-one observations."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.factor = np.zeros((WIDTH,WIDTH))
        self.n = 0

    def add(self, vector: np.ndarray) -> None:
        if vector.shape != (WIDTH,) or not np.isfinite(vector).all():
            raise ValueError('Expected a finite direction')
        if np.linalg.norm(vector) <= 1.e-11:
            return
        v = unit(vector)
        if self.direct:
            self.factor += np.outer(v,v)
        else:
            for i in range(WIDTH):
                row = self.factor[i,i:]
                length = np.hypot(row[0],v[i])
                if length:
                    c,s = row[0]/length, v[i]/length
                    row[:],v[i:] = c*row+s*v[i:], -s*row+c*v[i:]
        self.n += 1

    def gram(self) -> np.ndarray:
        return self.factor.copy() if self.direct else self.factor.T @ self.factor

    def matrix(self) -> np.ndarray:
        if not self.n:
            return np.eye(WIDTH)
        vals,Q = np.linalg.eigh(self.gram()/self.n)
        if vals[-1]-vals[-2] < 1.e-9:
            return np.eye(WIDTH)
        v = Q[:,-1]
        alpha = .9*self.n/(self.n+.5)
        return (1-alpha)*np.eye(WIDTH) + (alpha*WIDTH)*np.outer(v,v)


class Compact(Mix):
    """Sealed old outputs remain individually accessible. Only the learning cache is bounded."""

    def __init__(self, channels, direct: bool = False):
        super().__init__('mix',channels)
        self.axes = {}
        self.direct = direct

    def seal(self) -> None:
        """Allow a new phrase to reuse the previous direction only after a real paid receipt."""
        if self.pending is not None:
            raise ValueError('Cannot change a live forecast')
        if self.live is None:
            return
        if self.live[0].n:
            w = self.w.copy()
            w.setflags(write=False)
            self.saved[self.key] = w
            for j,k in enumerate(self.key):
                idx = self.channels[k]
                if idx >= 0:
                    if (j,idx) not in self.axes:
                        self.axes[j,idx] = Axis(self.direct)
                    self.axes[j,idx].add(w[j*WIDTH:(j+1)*WIDTH])
        self.live = None
        self.key = None

    def prior(self, key: tuple) -> tuple:
        c = np.eye(D)
        counts = []
        for j,k in enumerate(key):
            axis = self.axes.get((j,self.channels[k]))
            counts.append(axis.n if axis else 0)
            if axis:
                sl = slice(j*WIDTH,(j+1)*WIDTH)
                c[sl,sl] = axis.matrix()
        return c,counts

    def listen(self, key: tuple) -> bool:
        if key!=self.key:
            self.seal()
        return super().listen(key)

    def decline(self) -> None:
        if self.pending is None:
            raise ValueError('No pending answer')
        self.pending = None
        self.turn += 1
        self.actions += 1
