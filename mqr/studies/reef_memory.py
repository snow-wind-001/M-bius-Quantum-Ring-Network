"""96-move online Go retrieval under an exact volatile byte limit."""

from __future__ import annotations

import numpy as np

from mqr.studies.dune_agent import IMAGE, MUL

WINDOW = 96
SHAPES = {12: (1, 2), 24: (2, 2), 32: (2, 3), 48: (4, 4), 80: (10, 10)}
BACKENDS = ('ring', 'queue', 'suffix', 'dense', 'contract')
COORDS = np.array([divmod(i, 10) for i in range(100)])
FEATURES = (COORDS - 4.5) / np.sqrt(8.25)


def _validate_lags(lags: np.ndarray, n: int) -> None:
    if (lags.shape != (n,) or lags.dtype.kind not in 'iu'
            or np.any(lags < 1) or np.any(lags > WINDOW)):
        raise ValueError('One delay in 1..96 required per row')


class Packed:
    """Only the byte string crosses steps. Each slot is a coarse cell or a point."""

    def __init__(self, mode: str, budget: int):
        if mode not in BACKENDS[:3] or budget not in SHAPES:
            raise ValueError('Unknown representation')
        self.mode, self.budget = mode, budget
        rows, cols = (10, 10) if mode == 'suffix' else SHAPES[budget]
        self.radix = rows * cols
        self.codes = tuple(((2 * r + 1) * rows // 20) * cols + (2 * c + 1) * cols // 20
                           for r in range(10) for c in range(10))
        self.capacity = 0
        while (self.capacity < WINDOW and
               self.radix ** (self.capacity + 1) <= 1 << (8 * budget)):
            self.capacity += 1
        self.size = self.radix ** self.capacity
        self.data = bytes(budget)

    def push(self, point: int) -> None:
        """Shift signed coordinates by -S then replace the wrapped digit."""
        if type(point) is not int or not 0 <= point < 100:
            raise ValueError('Expected a non-pass stone')
        word = int.from_bytes(self.data, 'little')
        if self.mode == 'ring':
            # Complement every radix digit. The wrapped digit is overwritten.
            word = self.size - 1 - word
        self.data = ((word * self.radix + self.codes[point]) % self.size).to_bytes(
            self.budget, 'little')

    def read(self, lag: int) -> int:
        """Return the slot label, or -1 when a suffix already lost the query."""
        if type(lag) is not int or not 1 <= lag <= WINDOW:
            raise ValueError('Lag must be in 1..96')
        if lag > self.capacity:
            return -1
        code = int.from_bytes(self.data, 'little') // self.radix ** (lag - 1) % self.radix
        return self.radix - 1 - code if self.mode == 'ring' and lag % 2 == 0 else code

    def probabilities(self, codes: np.ndarray) -> np.ndarray:
        """Return [n,100] uniform point probabilities within each observed cell."""
        feasible = (codes[:, None] == self.codes) | (codes[:, None] == -1)
        return feasible / feasible.sum(1, keepdims=True)


class Dense:
    """Quantized recurrent superposition. Each of n games has exactly d int8 cells."""

    def __init__(self, mode: str, budget: int):
        if mode not in ('dense', 'contract') or budget not in SHAPES:
            raise ValueError('Unknown dense memory')
        rng = np.random.default_rng(297000 + budget)
        q = np.linalg.qr(rng.normal(size=(budget, budget)))[0]
        b = np.linalg.qr(rng.normal(size=(budget, 2)), mode='reduced')[0]
        self.error = float(np.max(np.abs(q.T @ q - np.eye(budget))))
        self.a = (1. if mode == 'dense' else .98) * q
        # Static decoder from the independent, centered, unit-variance input model.
        v = b
        frames = []
        for _ in range(WINDOW):
            frames.append(v)
            v = self.a @ v
        covariance = sum(u @ u.T for u in frames)
        gain = 32. / np.sqrt(np.diag(covariance).max())
        self.b = gain * b
        precision = np.linalg.inv(covariance + .001 * np.eye(budget))
        decoder = [u.T @ precision for u in frames]
        self.weight = np.asarray(decoder) / gain
        self.var = np.maximum(.01, np.array([
            np.diag(np.eye(2) - w @ u) for w, u in zip(decoder, frames)
        ]))

    def static_bytes(self) -> int:
        """FP64 recurrence, projection, decoder and conditional noise diagonals."""
        return sum(t.nbytes for t in (self.a, self.b, self.weight, self.var))

    def encode(self, points: np.ndarray) -> np.ndarray:
        """Input [n,96] independent streams. Only the current column enters a step."""
        if (points.ndim != 2 or points.shape[1] != WINDOW or points.dtype.kind not in 'iu'
                or np.any(points < 0) or np.any(points >= 100)):
            raise ValueError('Expected 96 stones per game')
        state = np.zeros((len(points), self.a.shape[0]), dtype=np.int8)
        for col in points.T:
            z = state @ self.a.T + FEATURES[col] @ self.b.T
            state = np.clip(np.rint(z), -127, 127).astype(np.int8)
        return state

    def probabilities(self, state: np.ndarray, lags: np.ndarray) -> np.ndarray:
        """Approximate [n,100] posteriors after the previously unknown delay arrives."""
        _validate_lags(lags, len(state))
        if state.shape != (len(lags), len(self.a)) or state.dtype != np.int8:
            raise ValueError('Invalid code')
        mean = np.einsum('nij,nj->ni', self.weight[lags - 1], state)
        dist = ((FEATURES - mean[:, None, :]) ** 2 / self.var[lags - 1, None]).sum(2)
        raw = np.exp(-.5 * (dist - dist.min(1, keepdims=True)))
        return raw / raw.sum(1, keepdims=True)


def predict(points: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Marginalize [n,100] posteriors for second-choice probability under each D4 map."""
    if points.shape != (len(pairs), 100) or pairs.shape != (len(points), 2):
        raise ValueError('A point distribution and an ordered pair are required')
    a, b = pairs.T
    dist_a = ((COORDS[a, None] - COORDS) ** 2).sum(2)
    dist_b = ((COORDS[b, None] - COORDS) ** 2).sum(2)
    choose = (dist_b < dist_a) | ((dist_b == dist_a) & (b < a)[:, None])
    return np.column_stack([np.einsum('ij,ij->i', choose[:, p], points) for p in IMAGE])


def actions(prob: np.ndarray, pair: np.ndarray) -> np.ndarray:
    """Face a tie by choosing the point with the smaller row-major index."""
    return (prob > .5 + 1e-12) | ((np.abs(prob - .5) <= 1e-12)
                                & (pair[..., 1, None] < pair[..., 0, None]))


class Student:
    """Eight visible frames with unknown calibrations. All training is post-action."""

    def __init__(self, transfer: bool = True):
        self.transfer = transfer
        self.shared = np.full(8, 1. / 8)
        self.bank = np.full(8, 255, np.uint8)
        self.active = None
        self.pending = None
        self.prior = np.full(8, 1. / 8)
        self.likelihood = np.ones(8)
        self.paid = self.turn = 0

    def begin(self, frame: int) -> None:
        """Open the declared instruction. A previously sealed one is read-only."""
        if self.active is not None or type(frame) is not int or not 0 <= frame < 8:
            raise ValueError('Bad instruction or incomplete block')
        self.active = frame
        self.prior = .8 * self.shared + .025 if self.transfer else np.full(8, 1. / 8)
        self.likelihood.fill(1.)
        self.turn = 0

    def program(self) -> int:
        """Displayed transformation M after the most likely hidden calibration G."""
        if self.active is None:
            raise ValueError('No instruction')
        old = self.bank[self.active]
        if old != 255:
            return int(old)
        return MUL[self.active][int((self.prior * self.likelihood).argmax())]

    def offer(self, prob: np.ndarray, pair: np.ndarray) -> tuple[int, bool]:
        """Precommit a choice and a purchase using only a [8] observation."""
        if (self.active is None or self.pending is not None or self.turn >= 16
                or prob.shape != (8,) or not np.isfinite(prob).all()
                or np.any(prob < -1e-10) or np.any(prob > 1. + 1e-10)
                or pair.shape != (2,) or pair[0] == pair[1]):
            raise ValueError('Invalid or duplicate choice')
        buy = bool(self.bank[self.active] == 255)
        a = int(actions(prob, pair)[self.program()])
        self.pending = (a, buy, prob[list(MUL[self.active])])
        return a, buy

    def settle(self, correct: bool | None) -> None:
        """One reward bit if purchased. Unexposed labels cannot modify memory."""
        if self.pending is None:
            raise ValueError('No pending decision')
        a, buy, p = self.pending
        if (buy and type(correct) is not bool) or (not buy and correct is not None):
            raise ValueError('Wrong receipt')
        if buy:
            target = a ^ int(not correct)
            self.likelihood *= np.clip(p if target else 1. - p, .001, .999)
            self.likelihood /= self.likelihood.sum()
            self.paid += 1
        self.pending = None
        self.turn += 1

    def finish(self) -> None:
        """Condition shared evidence once per new instruction. Seal its own program."""
        if self.active is None or self.pending is not None or self.turn != 16:
            raise ValueError('All 16 choices must have been resolved')
        if self.bank[self.active] == 255:
            self.bank[self.active] = self.program()
            if self.transfer:
                self.shared *= .8 * self.likelihood + .025 * self.likelihood.sum()
                self.shared /= self.shared.sum()
        self.active = None

