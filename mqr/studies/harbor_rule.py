"""Online probability model for signed symmetric three-input rules in five intervals."""
from __future__ import annotations

import numpy as np

from mqr.studies.tide_filter import TRI, FIRST, SECOND, ODDS, entropy_pair, hypotheses

# A four-entry sign table indexed by the number of positive constituent votes.
# Among the 16 tables, remove the constants and quotient by a global sign.
TABLES = np.column_stack((2*((np.arange(7)[:, None] >> np.arange(3)) & 1)-1, np.ones(7, int)))
MODES = ('reset', 'place', 'law', 'joint', 'probe', 'inspect', 'early', 'early_reset')


def parts(code: int) -> tuple[int, int, int]:
    if not 0 < abs(code) <= len(TRI)*7:
        raise ValueError('Invalid signed table')
    col, op = divmod(abs(code)-1, 7)
    return col, op, 1 if code > 0 else -1


def rotation(bits: np.ndarray, code: int) -> np.ndarray:
    """Evaluate one deployed table with a quarter-turn per positive vote, [N,5,4] -> [N]."""
    if code == 0:
        return np.zeros(len(bits), dtype=int)
    col, op, direction = parts(code)
    u, v = np.ones(len(bits), dtype=np.int8), np.zeros(len(bits), dtype=np.int8)
    for a in TRI[col]:
        x = bits[:, a//4, a % 4]
        if not np.all(np.abs(x) == 1):
            raise ValueError('Missing history')
        u, v = np.where(x > 0, -v, u), np.where(x > 0, u, v)
    k = np.where(v == 0, 1-u, 2-v)
    return direction*TABLES[op, k]


def features(bits: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """All unsigned hypotheses by row, ordered by physical triple then truth table."""
    x = bits.reshape(len(bits), 20).astype(np.int8)
    a, b, c = TRI[columns].T
    k = (3+x[:, a]+x[:, b]+x[:, c])//2
    return TABLES.T[k].reshape(len(x), -1)


def challenge(pred: np.ndarray, code: int, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Select one positive and one negative prediction covering the most rival mass."""
    if (pred.ndim != 2 or len(pred) != 32 or pred.shape[1]*2 != weights.size or code == 0
            or abs(code) > pred.shape[1] or np.min(weights) < 0):
        raise ValueError('Malformed monitor')
    target = np.sign(code)*pred[:, abs(code)-1]
    # A rival survives when its prediction agrees on both rows. Clip round-off at zero.
    same = (pred == target[:, None]).astype(float)
    opp = 1.-same
    pos, neg = np.split(weights, 2)
    survivors = ((same*pos) @ same.T + (opp*neg) @ opp.T)[FIRST, SECOND]
    eligible = target[FIRST] != target[SECOND]
    if eligible.any():
        survivors[~eligible] = np.inf
    best = np.flatnonzero(survivors <= survivors.min()+1.e-12)[0]
    return np.array([FIRST[best], SECOND[best]]), float(np.clip(1.-survivors[best], 0., 1.))


def norm(p: np.ndarray) -> np.ndarray:
    return p/p.sum()


class Context:
    """Carry independent position and operator marginals without observing any change points."""

    def __init__(self, mode: str, fast: np.ndarray, mass: np.ndarray):
        if (mode not in MODES or fast.shape != (120,) or mass.shape != (120,)
                or not np.isfinite(fast+mass).all() or np.min(fast) < 0 or np.min(mass) < 0
                or not np.isclose(fast.sum(), 1.) or mass.sum() <= 0):
            raise ValueError('Invalid initial state')
        self.mode = mode
        self.fast, self.mass = [fast.copy(), np.ones(7)/7], [mass.copy(), np.ones(7)/7]
        self.use = [mode not in ('reset','early_reset','law'), mode not in ('reset','early_reset','place')]

    def priors(self) -> tuple[np.ndarray, np.ndarray]:
        def mix(i: int) -> np.ndarray:
            a, b = self.fast[i], self.mass[i]
            if not self.use[i]:
                return np.ones(len(a))/len(a)
            return .8*a+.1*norm(b)+.1/len(a)
        return mix(0), mix(1)

    def update(self, t: Trial) -> None:
        if t.window != 8 or t.pending is not None:
            raise RuntimeError('Exactly eight settled teaching windows required')
        p = t.joint*np.cosh(ODDS*t.corr.reshape(-1, 7)[t.map])
        self.fast = [norm(p.sum(1)), norm(p.sum(0))]
        for slow, new in zip(self.mass, self.fast):
            slow += new


class Trial:
    """Teacher sees predictions before any feedback. Last four windows are audit-only."""

    def __init__(self, context: Context, reference: np.ndarray):
        self.mode = context.mode
        self.robust = self.mode in ('probe', 'inspect', 'early', 'early_reset')
        self.early = self.mode in ('early', 'early_reset')
        self.columns, self.map = np.unique(hypotheses(reference), return_inverse=True)
        self.joint = np.outer(*context.priors())
        start = np.zeros((len(self.columns), 7))
        np.add.at(start, self.map, self.joint)
        self.prior = start.ravel()
        self.p = np.vstack((self.prior, self.prior))*.5
        self.corr = np.zeros(len(self.prior), dtype=int)
        self.audit = self.corr.copy()
        self.code = self.local = self.window = self.n = self.m = self.hits = self.base = 0
        self.confidence = 0.
        self.stop = self.done = False
        self.pending = None
        self.coverage: float | None = None

    @property
    def train_hits(self) -> int:
        return int((self.n+abs(int(self.corr[abs(self.local)-1])))//2) if self.local else 0

    def rival_scores(self) -> tuple[np.ndarray, int]:
        sums = self.corr+self.audit
        s = np.r_[sums, -sums]
        return s, self.local-1 if self.local > 0 else len(sums)-self.local-1

    def gap(self) -> int:
        scores, i = self.rival_scores()
        selected = int(scores[i])
        scores[i] = -1000
        return (selected-int(scores.max()))//2

    def offer(self, bits: np.ndarray, lottery: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.pending is not None or self.window >= 12:
            raise RuntimeError('Only one open transaction per window')
        if (bits.shape != (32, 5, 4) or bits.dtype.kind not in 'if' or not np.all(np.abs(bits) == 1)
                or lottery.shape != (2,) or lottery.dtype.kind not in 'iu'
                or not 0 <= lottery[0] < lottery[1] < 32):
            raise ValueError('Expected 32 signed histories and a sorted lottery')
        pred = features(bits, self.columns)
        self.coverage = None
        if self.window < 8:
            if self.stop:
                choice = lottery[:0]
            else:
                p = self.p
                if self.robust:
                    weak = norm(np.exp(ODDS*np.stack((self.corr,-self.corr))))
                    p = .75*p+.25*weak
                choice = entropy_pair(pred, *p)
        elif self.done:
            choice = lottery[:0]
        elif self.mode == 'inspect' or self.early:
            scores, i = self.rival_scores()
            scores[i] = -1000
            rivals = norm(np.exp(ODDS*(scores-scores.max())))
            choice, self.coverage = challenge(pred, self.local, rivals)
        else:
            choice = lottery
        a = (np.sign(self.local)*pred[:, abs(self.local)-1] if self.local
             else np.zeros(len(bits), dtype=int))
        self.pending = pred[choice]
        return a, choice.copy()

    def settle(self, y: np.ndarray, predictions: np.ndarray, bias: float) -> None:
        """Consume the requested labels only. Audit rows never modify any fitted hypothesis."""
        x = self.pending
        if (x is None or y.shape != (len(x),) or predictions.shape != y.shape
                or not np.all(np.abs(y) == 1) or not np.all(np.abs(predictions) == 1)):
            raise ValueError('Missing or malformed paid verdicts')
        if self.window < 8 and len(y):
            self.n += len(y)
            self.corr += y @ x
            self.p = norm(self.prior*np.exp(ODDS*np.stack((self.corr, -self.corr))))
            i = int(self.p.max(0).argmax())
            self.confidence = float(self.p[:, i].max())
            direction = 1 if self.corr[i] >= 0 else -1
            self.local = direction*(i+1)
            self.code = direction*int(1+7*self.columns[i//7]+i % 7)
            self.stop = (self.confidence >= .9 and 8*self.train_hits >= 7*self.n
                         and (not self.robust or self.n >= 4))
        elif self.window >= 8 and len(y):
            self.m += len(y)
            self.audit += y @ x
            self.hits += int((predictions == y).sum())
            self.base += int(((y > 0) == (bias >= 0)).sum())
            self.done = (self.early and self.m in (4, 6) and self.hits == self.m
                         and self.hits > self.base and self.gap() >= 2)
        self.pending = None
        self.window += 1
