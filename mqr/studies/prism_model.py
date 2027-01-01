"""Directional transfer from paid Go actions. Predict before receiving a verdict."""
from __future__ import annotations

from math import erfc, sqrt

import numpy as np

from mqr.studies.loom_bank import Axis
from mqr.studies.loom_filter import D, WIDTH, Posterior, unit

SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
THRESHOLD = .5*erfc(1.25/sqrt(2.))
OPTIONS = ('evidence', 'public', 'neutral', 'force', 'queue', 'matched', 'full', 'equal',
           'every', 'cold')


class Direction:
    """Givens update of R.T @ R for previous [6] directions with nonnegative weights."""

    def __init__(self, direct: bool = False):
        self.root = Axis(direct)
        self.mass = 0.

    def add(self, vector: np.ndarray, weight: float) -> None:
        if vector.shape != (WIDTH,) or not np.isfinite(vector).all() or not 0. <= weight <= 1.:
            raise ValueError('Expected a finite direction and probability')
        if weight == 0. or np.linalg.norm(vector) <= 1.e-11:
            return
        v = unit(vector)*sqrt(weight)
        factor = self.root.factor
        if self.root.direct:
            factor += np.outer(v, v)
        else:
            for i in range(WIDTH):
                row = factor[i, i:]
                length = np.hypot(row[0], v[i])
                if length:
                    c, s = row[0]/length, v[i]/length
                    row[:], v[i:] = c*row+s*v[i:], c*v[i:]-s*row
        self.mass += weight
        self.root.n += 1

    def estimate(self, index: int) -> tuple[np.ndarray, float]:
        if not 0 <= index < WIDTH:
            raise ValueError('Unknown language channel')
        e = np.eye(WIDTH)[index]
        scatter = self.root.gram() + .65*np.outer(e, e)
        a, b = np.linalg.eigh(scatter)
        v = e if a[-1]-a[-2] < 1.e-9 else b[:, -1]
        if v[index] < 0:
            v = -v
        return v, .60+.36*self.mass/(1.+self.mass)


class Evidence:
    """Five adaptive probit predictors competing on exactly the same sequence of purchases."""

    def __init__(self, channels, mode: str = 'evidence'):
        if mode not in OPTIONS:
            raise ValueError('Unknown transfer policy')
        self.mode = mode
        self.channels = channels
        self.saved = {}
        self.axes = {}
        self.key = self.pending = self.live = None
        self.turn = self.actions = self.paid = 0
        self.posterior = np.array([.5, .125, .125, .125, .125])
        self.past = .5
        self.loss = np.zeros(6)
        self.n = 0

    @property
    def weight(self) -> float:
        return float(self.posterior[1:].sum())

    @property
    def w(self) -> np.ndarray:
        if self.live is None:
            return self.saved[self.key]
        if not self.n:
            return np.zeros(D)
        return unit(self.posterior @ np.stack([p.m for p in self.live]))

    def _entry(self) -> float:
        if self.mode in ('neutral', 'equal'):
            return .5
        if self.mode == 'force':
            return 1.
        if self.mode == 'cold':
            return 0.
        return .15+.70*self.past

    def _direction(self, j: int, idx: int) -> tuple:
        axis = self.axes.get((j, idx))
        if axis is None:
            axis = Direction(self.mode == 'queue')
        v, a = axis.estimate(idx)
        if self.mode == 'public':
            v = np.eye(WIDTH)[idx]
        return v, a

    def _start(self, key: tuple) -> None:
        anchors = [self._direction(j, self.channels[k]) for j,k in enumerate(key)]
        diag = np.repeat([1.-a for _,a in anchors], WIDTH)
        c = np.diag(diag)
        self.live = [Posterior(np.eye(D))]
        for signs in SIGNS:
            branch = Posterior(c)
            branch.m = np.concatenate([t*sqrt(WIDTH*a)*v for (v,a),t in zip(anchors,signs)])
            self.live.append(branch)
        g = self._entry()
        self.posterior = np.array([1.-g]+[g/4]*4)
        self.loss[:] = 0.
        self.n = 0

    def seal(self) -> None:
        if self.pending is not None:
            raise ValueError('Outstanding action')
        if self.live and self.n:
            z = self.w.copy()
            z.setflags(write=False)
            self.saved[self.key] = z
            self.past = min(1., max(0., self.weight))
            for j,k in enumerate(self.key):
                channel = (j, self.channels[k])
                if channel not in self.axes:
                    self.axes[channel] = Direction(self.mode == 'queue')
                electrode = self.live[0].m[j*WIDTH:(j+1)*WIDTH]
                mass = 1. if self.mode == 'every' else self.past
                self.axes[channel].add(electrode, mass)
        self.live = self.key = None

    def listen(self, key: tuple) -> bool:
        if self.pending is not None:
            raise ValueError('Outstanding action')
        if self.key == key:
            return self.live is not None
        if len(key) != 2 or any(not 0 <= self.channels[k] < WIDTH for k in key):
            raise ValueError('Expected two channel descriptions')
        self.seal()
        self.key, self.turn = key, 0
        if key not in self.saved:
            self._start(key)
        return self.live is not None

    def propose(self, key: tuple, delta: np.ndarray, selected: bool | None = None,
                *, request: bool = False) -> tuple:
        """Commit to action and purchase before a verdict becomes available."""
        if delta.shape != (D,) or not np.isfinite(delta).all():
            raise ValueError('Expected a finite [12] observation')
        active = self.listen(key)
        x = unit(delta)
        p = None
        uncertainty = None
        ask = False
        if active:
            z = [model.decide(x) for model in self.live]
            p = np.array([.5*erfc((1-2*i)*v/sqrt(2.)) for i,v in z])
            p = np.clip(p, .002, .998)
            prediction = float(self.posterior @ p)
            uncertainty = min(prediction, 1.-prediction)
            ask = self.turn < 4 or uncertainty >= THRESHOLD or self.mode == 'full' or request
            if self.mode == 'matched':
                if type(selected) is not bool:
                    raise ValueError('Expected external purchase mask')
                ask = selected
        elif request:
            raise ValueError('Closed for teaching')
        choice = int(self.w @ x > 0.)
        self.pending = choice, x, bool(ask), p
        return choice, bool(ask), uncertainty

    def decline(self) -> None:
        if self.pending is None:
            raise ValueError('No outstanding action')
        self.actions += 1
        self.turn += 1
        self.pending = None

    def settle(self, correct: bool | None) -> float:
        if self.pending is None:
            raise ValueError('No outstanding action')
        choice, x, ask, probability = self.pending
        if not ask:
            if correct is not None:
                raise ValueError('Unsolicited verdict')
            self.decline()
            return 0.
        if type(correct) is not bool:
            raise ValueError('Expected an explicit verdict')
        y = choice if correct else 1-choice
        p = probability if y else 1.-probability
        z = self.posterior*p
        before = self.w
        self.loss[:-1] -= np.log(p)
        self.loss[-1] -= np.log(z.sum())
        self.posterior = z/z.sum()
        if self.mode == 'equal':
            self.posterior[0] = .5
            self.posterior[1:] *= .5/self.posterior[1:].sum()
        for model in self.live:
            model.update(x,y)
        self.n += 1
        self.paid += 1
        step = float(np.linalg.norm(self.w-before))
        self.decline()
        return step
