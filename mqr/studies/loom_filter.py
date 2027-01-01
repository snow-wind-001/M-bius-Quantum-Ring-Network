"""E32. Transfer the axes of previous preference models, without inheriting their signs."""
from __future__ import annotations

from math import erfc, exp, pi, sqrt

import numpy as np

WIDTH = 6
D = 2*WIDTH
NOISE = .08
MODES = ('transfer','reset','pooled','letters','matched','full','coldfull','queue','last')


class OrthogonalDelay:
    """Signed orthogonal 32-cycle with an overwrite at one location. Zero means empty."""

    def __init__(self, queue: bool = False):
        self.queue = queue
        self.state = [0]*32

    def push(self, point: int) -> None:
        if type(point) is not int or not 0 <= point < 100:
            raise ValueError('Expected a stone')
        if self.queue:
            self.state = [point+1] + self.state[:-1]
            return
        # Q has a negative wrap link; its image on the incoming coordinate is overwritten.
        self.state = [-self.state[-1]] + self.state[:-1]
        self.state[0] = point + 1

    def query(self, offsets: tuple[int,...]) -> list[int]:
        if any(i < 1 or i > 32 or not self.state[i-1] for i in offsets):
            raise ValueError('Unavailable history')
        return [self.state[i-1]-1 for i in offsets]


def unit(x: np.ndarray) -> np.ndarray:
    return x/max(1.e-14,float(np.linalg.norm(x)))


def ratio(t: float) -> float:
    """phi(t)/Phi(t), evaluated at finite t. The tail expansion avoids underflow."""
    if t < -18.:
        a = -t
        return a+1/a-2/a**3+10/a**5-74/a**7
    return sqrt(2/pi)*exp(-.5*t*t)/erfc(-t/sqrt(2))


def metric(vectors: np.ndarray, sim: np.ndarray) -> np.ndarray:
    """Unit trace per coordinate. The result is invariant to flipping any previous vector."""
    if vectors.shape != (len(sim),WIDTH) or not len(sim):
        raise ValueError('Expected a previous direction for each similarity')
    wt = np.exp(16*(sim-sim.max()))
    wt /= wt.sum()
    length = np.linalg.norm(vectors,axis=1)
    rows = vectors / np.maximum(length[:,None],1e-14)
    a = .2+.8*wt[length<=1.e-14].sum()
    return a*np.eye(WIDTH) + (WIDTH*.8)*((rows.T*wt) @ rows)


class Posterior:
    """Gaussian moment matching for probit binary feedback, not an exact posterior after step one."""

    def __init__(self, covariance: np.ndarray, noise: float = NOISE):
        if (covariance.shape != (D,D) or not np.isfinite(covariance).all() or noise <= 0
                or not np.allclose(covariance,covariance.T,rtol=0,atol=1.e-10)):
            raise ValueError('Invalid prior')
        self.m = np.zeros(D)
        self.L = np.linalg.cholesky(covariance)
        self.noise = noise
        self.n = 0

    def decide(self, x: np.ndarray) -> tuple[int,float]:
        z = self.L.T @ x
        t = float(self.m @ x) / sqrt(float(z @ z)+self.noise**2)
        return int(t>0),abs(t)

    def update(self, x: np.ndarray, y: int) -> float:
        """x is the normalized second-minus-first vector, y is the preferred option index."""
        if y not in (0,1):
            raise ValueError('Unknown response')
        f = self.L.T @ x
        v = f/sqrt(float(f @ f)+self.noise**2)
        t = (2*y-1)*float(self.m @ x)/sqrt(float(f @ f)+self.noise**2)
        r = ratio(t)
        k = r*(r+t)
        if not (0 <= k <= 1+1.e-8):
            raise ArithmeticError('Invalid curvature')
        z = self.L @ v
        change = (2*y-1)*r*z
        coef = k/(1+sqrt(max(0.,1-k*float(v @ v))))
        self.L -= coef*np.outer(z,v)
        self.m += change
        self.n += 1
        return float(np.linalg.norm(change))


class Learner:
    """Input consists of two text keys and a public Go feature vector. A new pair allocates a row."""

    def __init__(self, mode: str, similarity: np.ndarray):
        if mode not in MODES:
            raise ValueError('Unknown learner')
        self.mode = mode
        self.sim = similarity
        self.saved = {}
        self.key = self.pending = self.live = None
        self.actions = self.paid = self.turn = 0
        self.bound = 0.

    def prior(self, key: tuple) -> np.ndarray:
        C = np.eye(D)
        if self.mode in ('reset','coldfull') or not self.saved:
            return C
        prev = list(self.saved)
        if self.mode=='last':
            prev = prev[-1:]
        for k in (0,1):
            indices = [p[k] for p in prev]
            s = self.sim[key[k], indices] if self.mode!='pooled' else np.zeros(len(indices))
            sl = slice(k*WIDTH,(k+1)*WIDTH)
            C[sl,sl] = metric(np.stack([self.saved[p][sl] for p in prev]),s)
        return C

    def listen(self, key: tuple) -> bool:
        """Observable change of phrase. No indication of novelty or teacher label is accepted."""
        if self.pending is not None:
            raise ValueError('Unsettled move')
        if key != self.key:
            if self.live is not None and self.live.n:
                old = self.live.m.copy()
                old.setflags(write=False)
                self.saved[self.key] = old
            self.key = key
            self.live = None if key in self.saved else Posterior(self.prior(key))
            self.turn = 0
        return self.live is not None

    @property
    def w(self) -> np.ndarray:
        return self.live.m if self.live is not None else self.saved[self.key]

    def propose(self, key: tuple, delta: np.ndarray, selected: bool | None = None) -> tuple:
        if delta.shape != (D,) or not np.isfinite(delta).all():
            raise ValueError('Expected finite [12] difference')
        novel = self.listen(key)
        x = unit(delta)
        if not novel:
            a, ask, margin = int(self.w@x>0.), False, None
        else:
            a, margin = self.live.decide(x)
            ask = self.mode in ('full','coldfull') or self.turn<4 or margin<=1.25
            if self.mode=='matched':
                if type(selected) is not bool:
                    raise ValueError('Missing quota')
                ask = selected
        self.pending = (a,x,bool(ask))
        return a, bool(ask), margin

    def settle(self, correct: bool | None) -> float:
        if self.pending is None:
            raise ValueError('No outstanding move')
        a,x,ask = self.pending
        if (ask and type(correct) is not bool) or (not ask and correct is not None):
            raise ValueError('Only requested answers are allowed')
        step = 0.
        if ask:
            step = self.live.update(x, a if correct else 1-a)
            self.paid += 1
        self.actions += 1
        self.turn += 1
        self.pending = None
        return step
