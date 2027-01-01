"""Balanced temporal features for the 72+24 move late-query experiment."""

from __future__ import annotations

import numpy as np

LENGTH = 72
TOTAL = 96
DIM = 48
BLOCK = 32
SLOTS = 12
RIDGE = 32.
ANG = np.arange(1, DIM // 2 + 1) * (2. * np.pi / LENGTH)
GAIN = np.sqrt(2. / LENGTH)
MODES = ('spin', 'leak', 'oblique', 'project', 'direct')
EXPLAINED = DIM / (LENGTH - 2)


def _input(x: np.ndarray) -> None:
    if x.ndim != 2 or x.shape[1] != LENGTH or np.any(np.abs(x) != 1):
        raise ValueError('Expected [game,72] signs')


def _query(t: np.ndarray, n: int) -> None:
    if t.shape != (n,) or t.dtype.kind not in 'iu' or np.any(t < 0) or np.any(t >= LENGTH):
        raise ValueError('Expected one zero-based query per game')


def frame(age: np.ndarray) -> np.ndarray:
    """Real Fourier columns ordered as [cos_1,sin_1,...] for vector ages."""
    phase = np.asarray(age)[:, None] * ANG
    return GAIN * np.stack((np.cos(phase), np.sin(phase)), axis=-1).reshape(len(age), DIM)


# Offset features for the query-relative queue and common analytical score bank.
RELATIVE = frame(-np.arange(LENGTH))


def matrix(mode: str) -> np.ndarray:
    """Exact [48,72] map in FP64 before rounding, including the final idle span."""
    if mode not in MODES[:3]:
        raise ValueError(mode)
    age = TOTAL - 1 - np.arange(LENGTH)
    a = frame(age).T
    if mode == 'leak':
        a *= .98 ** age
    if mode == 'oblique':
        a[1::2] *= 4.
    return a


def linear_decoder(mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Best linear reconstruction and R² per position for color-balanced signs."""
    center = np.eye(LENGTH)
    for c in (0, 1):
        center[c::2, c::2] -= 2. / LENGTH
    b = matrix(mode) @ center
    decoder = np.linalg.pinv(b)
    return decoder, (LENGTH / (LENGTH - 2)) * np.diag(decoder @ b)


class Memory:
    """Time-invariant planar recurrences or a 9-byte queue with a public clock."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        if mode in MODES[:3]:
            k = 4. if mode == 'oblique' else 1.
            r = .98 if mode == 'leak' else 1.
            cos, sin = np.cos(ANG) * r, np.sin(ANG) * r
            self.blocks = np.stack([cos, -sin / k, sin * k], axis=0).astype('f')
            # Make global RMS equal by accounting for the known input covariance.
            centered = matrix(mode)
            centered[1::2] /= k
            for c in (0, 1):
                centered[:, c::2] -= centered[:, c::2].mean(1, keepdims=True)
            self.norm = np.float32(np.sqrt(DIM / np.square(centered).sum()))
            self.k = np.float32(k)

    def encode(self, signs: np.ndarray) -> np.ndarray:
        """Encode [n,72] signs. Last 24 updates have zero common input."""
        _input(signs)
        n = len(signs)
        if self.mode in MODES[3:]:
            h = np.zeros((n, LENGTH // 8), dtype=np.uint8)
            for j in range(TOTAL):
                if j < LENGTH:
                    h[:, j // 8] |= (signs[:, j] > 0).astype('u1') << (j % 8)
            return h
        h = np.zeros((n, DIM), dtype='f')
        a, b, c = self.blocks
        for j in range(TOTAL):
            u, v = h[:, ::2], h[:, 1::2]
            next_u = a * u + b * v
            next_v = c * u + a * v
            if j < LENGTH:
                next_u += (signs[:, j:j + 1] * np.float32(GAIN))
            h[:, ::2], h[:, 1::2] = next_u, next_v
        return h

    def read(self, h: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Return [n,d] features. Relative lag 0 always denotes the public query."""
        _query(t, len(h))
        if self.mode in MODES[3:]:
            if h.shape != (len(h), LENGTH // 8) or h.dtype != np.uint8:
                raise ValueError('Expected 9 bytes per game')
            x = np.unpackbits(h, axis=1, bitorder='little').astype(float) * 2. - 1.
            z = x[np.arange(len(h))[:, None], (t[:, None] + np.arange(LENGTH)) % LENGTH]
            return z @ RELATIVE if self.mode == 'project' else z
        if h.shape != (len(h), DIM):
            raise ValueError('Expected 48 lanes')
        phase = (t.astype(int) - TOTAL + 1)[:, None] * ANG
        a, b = np.cos(phase), np.sin(phase)
        u, v = h[:, ::2], h[:, 1::2] / self.k
        z = np.empty((len(h), DIM))
        z[:, ::2], z[:, 1::2] = a * u - b * v, b * u + a * v
        return self.norm * z


class Ridge:
    """A shared signed readout with rank-one post-choice least-squares updates."""

    def __init__(self, d: int):
        self.w = np.zeros(d)
        self.p = np.eye(d) / RIDGE
        self.pending = None

    def offer(self, z: np.ndarray) -> bool:
        """One positive/negative action. A zero score chooses the lower index."""
        if self.pending is not None or z.shape != self.w.shape or not np.isfinite(z).all():
            raise ValueError('Bad features or pending purchase')
        action = bool(self.w @ z > 0.)
        self.pending = (z.copy(), action)
        return action

    def settle(self, correct: bool) -> float:
        """Update from the purchased correctness bit and return the step length."""
        if self.pending is None or type(correct) is not bool:
            raise ValueError('Missing action or bad receipt')
        z, action = self.pending
        y = 1. if action == correct else -1.
        v = self.p @ z
        g = v / (1. + z @ v)
        self.p -= np.outer(g, v)
        step = g * (y - self.w @ z)
        self.w += step
        self.pending = None
        return float(np.linalg.norm(step))


class Offsets:
    """Known shift family. Select the maximum-evidence offset with first-index ties."""

    def __init__(self, exact: bool):
        self.exact = exact
        self.logw = np.ones(LENGTH, dtype=bool) if exact else np.zeros(LENGTH)
        self.pending = None

    def program(self) -> int:
        """Point estimate of offset for the current task."""
        return int(self.logw.argmax())

    def offer(self, scores: np.ndarray) -> bool:
        """Queue signs (exact) or reconstructed signs (approximate) for all shifts."""
        if (self.pending is not None or scores.shape != (LENGTH,)
                or not np.isfinite(scores).all() or (self.exact and np.any(np.abs(scores) != 1))):
            raise ValueError('Bad scores or pending purchase')
        action = bool(scores[self.program()] > 0.)
        self.pending = (scores.copy(), action)
        return action

    def settle(self, correct: bool) -> float:
        """Return the norm of the evidence change after one feedback bit."""
        if self.pending is None or type(correct) is not bool:
            raise ValueError('Missing action or bad receipt')
        scores, action = self.pending
        y = 1. if action == correct else -1.
        if self.exact:
            remaining = self.logw & (scores == y)
            if not remaining.any():
                raise ValueError('No consistent shift')
            norm = np.sqrt((self.logw ^ remaining).sum())
            self.logw = remaining
        else:
            step = -np.logaddexp(0., -2. * y * scores / (1. - EXPLAINED))
            self.logw += step
            norm = np.linalg.norm(step)
        self.pending = None
        return float(norm)
