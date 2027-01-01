"""E37. Width-six field calibrator with geometric protection of paid old behavior."""
from __future__ import annotations

from itertools import combinations
import re

import numpy as np

from mqr.studies.cove_dialog import givens

# Deliberately generic, fixed prior to scoring. Arabic digits have already become <n>.
VALUE = re.compile(
    r'<n>|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
    r'couple|few|today|tomorrow|tonight|morning|noon|afternoon|evening|'
    r'monday|tuesday|wednesday|thursday|friday|saturday|sunday|'
    r'small|medium|large|extra large|tall|grande|venti|short|size|'
    r'count|many|people|guests|date|time|hour|minutes?|am|pm)\b', re.I)
RESET = {'reset','reset_full','same','blank_reset'}
WEIGHTS = {'weights','weights_same'}
MODES = ('main','reset','weights','full','same','reset_full','unprotected','noagent',
         'nocue','direct','weights_same','blank','blank_reset')


def words(rows: list) -> np.ndarray:
    """Return ±1 cue indicators of agent and user. Domain strings are ignored."""
    return np.asarray([[1. if VALUE.search(t) else -1. for t in row[:2]] for row in rows])


def design(margins: np.ndarray, cues: np.ndarray, mode: str) -> np.ndarray:
    """Input [n,3] and [n,2]. Rotate the previous speaker's scalar through 90 degrees."""
    n = len(margins)
    if margins.shape != (n,3) or cues.shape != (n,2):
        raise ValueError('Three margins and two cues expected')
    if not np.isfinite(margins).all() or not np.isin(cues, [-1.,1.]).all():
        raise ValueError('Nonfinite or missing observation')
    h = np.zeros((n,2))
    for value in margins[:,:2].T:
        h = h @ np.array([[0.,1.],[-1.,0.]])
        h[:,0] += value
    x = np.column_stack((np.ones(n),h[:,1],h[:,0],margins[:,2],cues))
    if mode == 'noagent':
        x[:,[1,3,4]] = 0.
    elif mode == 'nocue':
        x[:,4:] = 0.
    return x


def project(x0: np.ndarray, solve, rows: list) -> tuple:
    """Minimize squared H-distance subject to z·x >= m for the few saved old rows.

    solve(x) returns H^{-1}x. An independent active subset suffices even with
    redundant rows. Any solution satisfying all KKT conditions is globally optimal.
    """
    if not rows:
        return x0.copy(), 0, 0.
    z = np.stack([r[0] for r in rows])
    m = np.array([r[1] for r in rows])
    d = z @ x0 - m
    if d.min() >= -1.e-12:
        return x0.copy(), 0, float(d.min())
    a = solve(z.T)
    for n in range(1,min(len(rows),len(x0))+1):
        for at in combinations(range(len(rows)),n):
            idx = list(at)
            g = z[idx] @ a[:,idx]
            if np.linalg.matrix_rank(g) < n:
                continue
            lagrange = np.linalg.solve(g,-d[idx])
            if np.min(lagrange) < -1.e-11:
                continue
            w = x0 + a[:,idx] @ lagrange
            slack = float((z @ w - m).min())
            if slack >= -1.e-10:
                return w,n,slack
    raise ArithmeticError('No feasible active set')


class Student:
    """Stream of [6] features with one optional binary receipt after the decision."""

    def __init__(self, mode: str = 'main') -> None:
        if mode not in MODES:
            raise ValueError('Unknown student')
        self.mode = mode
        self.w = np.array([0., 1/3, 1/3, 1/3, 0., 0.])
        if mode == 'noagent':
            self.w[1:4] = [0.,1.,0.]
        if mode in ('blank','blank_reset'):
            self.w.fill(0.)
        self.constraints = []
        self.queue = []
        self.pending = None
        self.n = 0
        self.reset_metric()

    def reset_metric(self) -> None:
        """Keep current weights, discarding cumulative curvature for a matched ablation."""
        if self.pending is not None or self.queue:
            raise RuntimeError('Only change prior between courses')
        self.r = (2. if self.mode == 'direct' else np.sqrt(2.)) * np.eye(6)
        self.b = 2. * self.w

    def solve(self, x: np.ndarray) -> np.ndarray:
        if self.mode == 'direct':
            return np.linalg.solve(self.r,x)
        return np.linalg.solve(self.r,np.linalg.solve(self.r.T,x))

    @property
    def nbytes(self) -> int:
        """Numerical payload, excluding Python objects and temporary linear systems."""
        return (self.w.nbytes + self.r.nbytes + self.b.nbytes +
                sum(x.nbytes + 8 for x,_ in self.constraints) + sum(x.nbytes for x in self.queue) +
                (0 if self.pending is None else self.pending.nbytes))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Read-only predictions. Tiny residuals at a tie are treated as zero."""
        return np.where(x @ self.w > 1.e-12, 1, -1)

    def decide(self, x: np.ndarray, forced: bool | None = None) -> tuple:
        if self.pending is not None:
            raise RuntimeError('Pending question')
        if x.shape != (6,) or not np.isfinite(x).all():
            raise ValueError('Expected a finite six-vector')
        requested = self.mode in ('full','reset_full') or abs(self.w@x)<.35 or x@self.solve(x)>.45
        buy = bool(requested if forced is None else forced)
        if buy:
            self.pending = x.copy()
        return int(self.predict(x)),buy

    def pay(self, y: int) -> dict:
        """Fit the exact constrained least-squares prefix using only purchased labels."""
        if self.pending is None or y not in (-1,1):
            raise RuntimeError('No valid receipt')
        x = self.pending
        self.pending = None
        if self.mode == 'direct':
            self.r += np.outer(x,x)
        else:
            givens(self.r,x)
        self.b += y*x
        free = self.solve(self.b)
        w,count,slack = project(free,self.solve,self.constraints)
        step = float(np.linalg.norm(w-self.w))
        self.w = w
        self.n += 1
        if self.mode != 'unprotected':
            self.queue.append(y*x)
        return dict(active=count,slack=slack,step=step)

    def seal(self) -> None:
        if self.pending is not None:
            raise RuntimeError('Pending question')
        correct = [z for z in self.queue if z @ self.w > 1.e-12]
        if correct:
            z = min(correct,key=lambda r:round(float(r @ self.w),12))
            self.constraints.append((z,.5*float(z @ self.w)))
        self.queue.clear()
