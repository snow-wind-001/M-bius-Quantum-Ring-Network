"""Segment-gated memories and prequential admission with paid binary judgments."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

SIZE = 24
WIDTH = 22
ALPHA = 12 / 11
MODES = ('spin', 'oblique', 'spin_clean', 'oblique_clean', 'bits')


def lower(hits: int, n: int) -> float:
    """One-sided exact binomial lower bound. Spend 0.004 or 0.012 per test."""
    if n not in (8, 16) or not 0 <= hits <= n:
        raise ValueError('Bad binomial test')
    if not hits:
        return 0.
    alpha = .004 if n == 8 else .012
    lo, hi = 0., 1.
    for _ in range(55):
        p = (lo + hi) / 2
        mass = sum(comb(n, j)*p**j*(1-p)**(n-j) for j in range(hits, n+1))
        if mass < alpha:
            lo = p
        else:
            hi = p
    return lo


class Filter:
    """Shared FP32 recurrence, FP64 linear minimum-MSE reconstruction tables."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        if mode == 'bits':
            return
        self.sigma = 0. if mode.endswith('clean') else .5
        k = 4. if mode.startswith('oblique') else 1.
        g = np.sqrt(2 / (1 + k*k))
        theta = 2 * np.pi * np.arange(1, 12) / SIZE
        a, b = np.cos(theta), np.sin(theta)
        self.block = np.array([a, -b / k, k*b], dtype='f')
        self.gain = np.float32(g / np.sqrt(12))
        # All segment starts differ by complete periods.
        phase = theta[:, None] * (95 - np.arange(SIZE))
        scale = np.tile([g, k*g], WIDTH // 2)[:, None]
        basis = np.stack([np.cos(phase), np.sin(phase)], 1).reshape(WIDTH, SIZE)
        matrix = scale * basis / np.sqrt(12)
        self.decoder = ALPHA * matrix / (ALPHA * scale**2 + self.sigma**2)

    def read(self, h: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """[n,22] final states and external standard noise to [n,24] signed decisions."""
        y = h.astype(float) + self.sigma * noise
        return y @ self.decoder > 0.


class Ring:
    """A physical segment with reusable FP32 scratch. Never shares state across games."""

    def __init__(self, band: int):
        if band not in range(3):
            raise ValueError('Invalid segment')
        self.band = band
        self.h = np.zeros((1, WIDTH), dtype='f')

    def run(self, filt: Filter, x: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Read [n,72] signs causally, emit [n,24] decisions before any cue."""
        lo = self.band * SIZE
        a, b, c = filt.block
        if len(x) != len(self.h):
            self.h = np.empty((len(x), WIDTH), dtype='f')
        self.h.fill(0.)
        u, v = self.h[:, ::2], self.h[:, 1::2]
        for j in range(96):
            new = a * u + b * v
            if lo <= j < lo + SIZE:
                new += filt.gain * x[:, j:j+1]
            v[:] = c * u + a * v
            u[:] = new
        out = filt.read(self.h, noise[:, self.band])
        self.h = np.zeros((1, WIDTH), dtype='f')
        return out


def digital(x: np.ndarray) -> np.ndarray:
    """Store exactly [n,9] unsigned bytes before the cue. Unpack after writing."""
    h = np.zeros((len(x), 9), dtype='u1')
    for j in range(72):
        h[:, j // 8] |= (x[:, j] > 0).astype('u1') << (j % 8)
    return np.unpackbits(h, axis=1, bitorder='little').astype(bool).reshape(-1, 3, SIZE)


@dataclass(frozen=True)
class Config:
    """The last two switches distinguish physical capacity and executed capacity."""
    mode: str = 'spin'
    search: str = 'serial'
    fast: bool = True
    dense: bool = False

    def __post_init__(self):
        if self.mode not in MODES or self.search not in ('serial', 'full', 'one'):
            raise ValueError('Unknown policy')
        if (self.mode == 'bits' or self.dense) and self.search != 'full':
            raise ValueError('Unsupported execution')


class Trial:
    """One batch of candidate programs. Fit and validation feedback are disjoint."""

    def __init__(self, bands: list[int], prior: int | None):
        self.bands = bands.copy()
        self.prior = prior
        self.hits = np.zeros((len(bands), SIZE), dtype='u1')
        self.valid = np.zeros(len(bands), dtype='u1')
        self.at = 0
        self.pending = None
        self.quick = []
        self.chosen = None
        self.closed = False

    def offer(self, responses: np.ndarray, query: int) -> bool:
        """Commit an action. Responses [candidate,24] arrive before the late index."""
        if (self.pending is not None or self.closed or responses.shape != self.hits.shape
                or responses.dtype != np.bool_ or not 0 <= query < SIZE):
            raise ValueError('Invalid commitment')
        if self.at < 16:
            band, offset = divmod(int(self.hits.argmax()), SIZE)
            if self.prior is not None:
                favored = self.hits[:, self.prior].argmax()
                if self.hits[favored, self.prior] == self.hits[band, offset]:
                    band, offset = int(favored), self.prior
            current = np.roll(responses, -int(query), axis=1)
            action = bool(current[band, offset])
        else:
            current = responses[np.arange(len(self.bands)), (query + self.fitted) % SIZE]
            action = bool(current[self.best])
        self.pending = (action, current)
        return action

    def settle(self, reward: bool) -> None:
        """Consume a correctness bit only. Early test never uses a fitted offset."""
        if self.pending is None or type(reward) is not bool:
            raise ValueError('Missing offer or bad receipt')
        action, current = self.pending
        self.pending = None
        label = action == reward
        if self.at < 16:
            self.hits += current == label
        else:
            self.valid += current == label
        self.at += 1
        if self.at == 8 and self.prior is not None:
            self.quick = self.hits[:, self.prior].tolist()
            if max(self.quick) == 8:
                self.chosen = 24 * self.bands[self.quick.index(8)] + self.prior
                self.closed = True
        if self.at == 16:
            self.fitted = self.hits.argmax(axis=1)
            maxima = self.hits.max(axis=1)
            if self.prior is not None:
                self.fitted[self.hits[:, self.prior] == maxima] = self.prior
            self.best = int(maxima.argmax())
            if self.prior is not None:
                ties = np.flatnonzero((self.fitted == self.prior) & (maxima == maxima.max()))
                if len(ties):
                    self.best = int(ties[0])
        if self.at == 32:
            i = int(self.valid.argmax())
            if self.valid[i] >= 13:
                self.chosen = 24 * self.bands[i] + int(self.fitted[i])
            self.closed = True

    def log(self) -> dict:
        if not self.closed:
            raise ValueError('Unfinished admission')
        return dict(bands=self.bands, quick=self.quick, selected=self.chosen,
                    fit=[] if self.at < 16 else self.fitted.tolist(),
                    validation=[] if self.at < 16 else self.valid.tolist())


class Bank:
    """Allocate actual shadow rings on demand. Preserve a byte program per lesson."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.filt = Filter(cfg.mode)
        self.program = 0
        self.latest = None
        self.owned = {0, 1, 2} if cfg.search == 'full' else {0}
        self.rings = {} if cfg.mode == 'bits' else {k: Ring(k) for k in self.owned}
        self.archive = bytearray()
        self.open = False

    def start(self) -> list[list[int]]:
        """Plan trials before seeing games. The second is run only after rejection."""
        if self.open:
            raise ValueError('Unfinished course')
        self.open = True
        self.histories = self.shadow = self.created = 0
        self.peak = len(self.rings)
        self.max_candidates = 0
        active = [self.program // SIZE]
        other = sorted({0, 1, 2} - set(active), key=lambda i: (i not in self.owned, i))
        return {'one': [active], 'full': [active + other], 'serial': [active, other]}[
            self.cfg.search]

    def trial(self, bands: list[int]) -> Trial:
        self.max_candidates = max(self.max_candidates, len(bands))
        return Trial(bands, self.latest if self.cfg.fast else None)

    def read(self, bands: list[int], x: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Return only requested signs. Charge all physical histories, including shadows."""
        if self.cfg.mode == 'bits':
            return digital(x)[:, bands]
        run = [0, 1, 2] if self.cfg.dense else bands
        self.histories += len(run) * len(x)
        self.shadow += len(set(run) - self.owned) * len(x)
        result = {}
        for band in run:
            if band not in self.rings:
                self.rings[band] = Ring(band)
                self.created += 1
            result[band] = self.rings[band].run(self.filt, x, noise)
        self.peak = max(self.peak, len(self.rings))
        return np.stack([result[k] for k in bands], axis=1)

    def finish(self, trial: Trial) -> None:
        """Commit a winner or perform an exact no-op. Destroy all unaccepted shadows."""
        if not self.open or not trial.closed:
            raise ValueError('Cannot commit')
        if trial.chosen is not None:
            self.program = trial.chosen
            self.owned.add(self.program // SIZE)
            self.latest = self.program % SIZE
        self.rings = {k: v for k, v in self.rings.items() if k in self.owned}
        self.archive.append(self.program)
        self.open = False
