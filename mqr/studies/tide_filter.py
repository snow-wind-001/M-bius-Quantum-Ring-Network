"""E12. Online evidence for where an old rule is used, with a fresh sign per exercise."""
from __future__ import annotations

from itertools import combinations, permutations

import numpy as np

MODES = ('reset', 'static', 'flat_active', 'independent', 'filter', 'active', 'recent')
TRI = np.asarray([p for p in combinations(range(20), 3) if len({k//4 for k in p}) == 3])
INDEX = np.full((20, 20, 20), -1, dtype=int)
INDEX[tuple(TRI.T)] = np.arange(len(TRI))
MAPS = np.array(list(permutations(range(5))))
K = len(TRI)
ODDS = .5*np.log(49.)
OUTLIER = .05
ONE = np.eye(1, len(MAPS))[0]
FLAT = np.full(len(MAPS), 1./len(MAPS))
UNIFORM = np.full(K, 1./K)
FIRST, SECOND = np.triu_indices(32, 1)


def products(bits: np.ndarray) -> np.ndarray:
    """All unsigned cross-interval triples from signed predictions [N,5,4]."""
    if (not isinstance(bits, np.ndarray) or bits.ndim != 3 or bits.shape[1:] != (5, 4)
            or bits.dtype.kind not in 'if' or not np.all(np.abs(bits) == 1)):
        raise ValueError('Need signed atomic predictions of shape [N,5,4]')
    x = bits.reshape(len(bits), 20).astype(np.int8)
    a, b, c = TRI.T
    return x[:, a]*x[:, b]*x[:, c]


def value(x: np.ndarray, code: int) -> np.ndarray:
    """Signed one-based code, with zero reserved for the unchanged native bias."""
    if not code:
        return np.zeros(len(x), dtype=int)
    return x[:, abs(code)-1]*np.sign(code)


def hypotheses(reference: np.ndarray) -> np.ndarray:
    """Map prior-predicted atom indices to a 120-vector of unsigned column indices."""
    ref = np.asarray(reference)
    if (ref.shape != (3,) or ref.dtype.kind not in 'iu' or ref.min() < 0 or ref.max() >= 20
            or len(set(ref//4)) != 3):
        raise ValueError('Need three atom indices at different remembered slots')
    remapped = np.sort(4*MAPS[:, ref//4]+ref % 4, axis=1)
    return INDEX[tuple(remapped.T)]


def entropy_pair(x: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Maximize joint predictive entropy on two different rows before seeing either label."""
    a = np.asarray(x, dtype=float)
    mean = .96*(a @ (pos-neg))
    cross = .96**2*((a*(pos+neg)) @ a.T)[FIRST, SECOND]
    u, v = mean[FIRST], mean[SECOND]
    dist = .25*np.stack((1+u+v+cross, 1+u-v-cross, 1-u+v-cross, 1-u-v+cross))
    # Break numerical ties by public row order, even with different BLAS reductions.
    h = -(dist*np.log(dist)).sum(0)
    best = np.flatnonzero(h >= h.max()-1.e-12)[0]
    return np.array([FIRST[best], SECOND[best]])


class Trial:
    """Eight teaching windows, then immutable prediction. Confirmation never enters this object."""

    def __init__(self, mode: str, weights: np.ndarray, reference: np.ndarray):
        self.mode = mode
        self.prior = weights.copy()
        self.which = hypotheses(reference)
        self.p = np.bincount(self.which, weights=self.prior, minlength=K)
        self.p = ((1-OUTLIER)*self.p+OUTLIER*UNIFORM
                  if mode not in ('reset', 'flat_active') else UNIFORM.copy())
        self.pos, self.neg = .5*self.p, .5*self.p
        self.corr = np.zeros(K, dtype=int)
        self.code = self.n = self.window = 0
        self.confidence = 0.
        self.stop = False
        self.pending = None
        self.evidence = np.ones(K)

    @property
    def hits(self) -> int:
        return (self.n+abs(int(self.corr[abs(self.code)-1])))//2 if self.code else 0

    def offer(self, bits: np.ndarray, lottery: np.ndarray) -> tuple:
        if self.pending is not None or self.window >= 8:
            raise RuntimeError('Settle each window before continuing, maximum eight')
        if (not isinstance(lottery, np.ndarray) or lottery.shape != (2,) or lottery.dtype.kind not in 'iu'
                or not 0 <= lottery[0] < lottery[1] < 32):
            raise ValueError('Need two sorted lottery rows')
        x = products(bits)
        if len(x) != 32:
            raise ValueError('Need a 32-row observation')
        if self.stop:
            ids = lottery[:0]
        elif self.mode in ('active', 'flat_active', 'independent', 'recent'):
            ids = entropy_pair(x, self.pos, self.neg)
        else:
            ids = lottery
        self.pending = x[ids].copy()
        return value(x, self.code), ids.copy()

    def feedback(self, y: np.ndarray) -> None:
        """Only labels reconstructed from the requested rows and committed A/B decisions."""
        if self.pending is None:
            raise RuntimeError('Offer first')
        if (not isinstance(y, np.ndarray) or y.shape != (len(self.pending),)
                or y.dtype.kind not in 'if' or not np.all(np.abs(y) == 1)):
            raise ValueError('Wrong number or type of reconstructed signs')
        if len(y):
            self.n += len(y)
            self.corr += y.astype(int) @ self.pending
            z = ODDS*self.corr
            a, b = np.exp(z), np.exp(-z)
            self.evidence = (a+b)*.5
            total = 2*(self.evidence @ self.p)
            self.pos, self.neg = self.p*a/total, self.p*b/total
            score = np.maximum(self.pos, self.neg)
            i = int(score.argmax())
            self.code = (i+1)*(1 if self.corr[i] >= 0 else -1)
            self.confidence = float(score[i])
            self.stop = self.confidence >= .9 and 8*self.hits >= 7*self.n
        self.window += 1
        self.pending = None


class Tracker:
    """Separate fast and cumulative beliefs over the uses of the old features."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError('Unknown transfer policy')
        self.mode = mode
        self.fast, self.mass = ONE.copy(), ONE.copy()
        self.busy: Trial | None = None
        self.finished = 0

    def weights(self) -> np.ndarray:
        if self.mode == 'static':
            return ONE.copy()
        if self.mode in ('reset', 'flat_active', 'independent'):
            return FLAT.copy()
        slow = self.mass/self.mass.sum() if self.mode != 'recent' else FLAT
        return .80*self.fast+.10*slow+.10*FLAT

    def start(self, reference: np.ndarray) -> Trial:
        if self.busy is not None:
            raise RuntimeError('A question is already open')
        self.busy = Trial(self.mode, self.weights(), reference)
        return self.busy

    def finish(self, trial: Trial) -> None:
        if (trial is not self.busy or trial is None or trial.window != 8 or trial.pending is not None):
            raise RuntimeError('Only one complete teaching phase can be closed')
        if self.mode in ('filter', 'active', 'recent'):
            # Marginalize the question-specific sign, then the contamination component.
            score = (1-OUTLIER)*trial.evidence[trial.which]+OUTLIER*trial.evidence.mean()
            update = trial.prior*score
            self.fast = update/update.sum()
            self.mass += self.fast
        self.finished += 1
        self.busy = None
