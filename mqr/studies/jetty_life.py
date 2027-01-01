"""Causal expert admission on the MovieLens continuation. No dataset dependency."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.buoy_natural import State
from mqr.studies.harbor_natural import checked

PERIODS = (480., 120., 1920.)
DECAY = 120.
VAR = .08
ACTIONS = ("freeze", "reuse", "wake", "expand")


@dataclass(frozen=True)
class Samples:
    """Only already exposed x [N,T,D], clocks and item priors [N,T]. No labels."""

    x: np.ndarray
    clock: np.ndarray
    base: np.ndarray

    def __post_init__(self) -> None:
        checked(self.x.ndim == 3 and self.x.shape[:2] == self.clock.shape == self.base.shape
                and np.isfinite(self.x).all() and np.isfinite(self.clock).all()
                and np.all((self.base >= 0) & (self.base <= 1)), "visible rows")


def payload(s: State) -> int:
    """Resident bytes of the floating-point filter and int64 clock."""
    return s.mean.nbytes+s.cov.nbytes+s.clock.nbytes


def subset(s: State, use: np.ndarray) -> State:
    return State(s.mean[use], s.cov[use], s.clock[use])


def patch(dest: State, use: np.ndarray, src: State) -> None:
    dest.mean[use], dest.cov[use], dest.clock[use] = src.mean, src.cov, src.clock


def start(root: State, extra: float | None) -> State:
    """Add the oscillator to a private copy. None means a cheap filter without the extra pair."""
    if extra is None:
        return State(root.mean.copy(), root.cov.copy(), root.clock.copy())
    checked(extra >= 0, "oscillator variance")
    n, d = root.mean.shape
    m, c = np.zeros((n, d+2)), np.zeros((n, d+2, d+2))
    m[:, :d], c[:, :d, :d] = root.mean, root.cov
    c[:, d:, d:] = np.eye(2)*extra
    return State(m, c, root.clock.copy())


def rot(dt: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    checked(period > 0, "clock period")
    theta = 2*np.pi*(dt % period)/period
    return np.cos(theta), np.sin(theta)


def _advance(s: State, d: int, stop: np.ndarray, period: float) -> None:
    """Apply the transition and process noise in-place to a private shadow."""
    dt = stop-s.clock
    checked(np.all(dt >= 0), "negative time")
    rho = np.exp(-dt/DECAY)
    s.mean[:, d] *= rho
    s.cov[:, d, :] *= rho[:, None]
    s.cov[:, :, d] *= rho[:, None]
    s.cov[:, d, d] += VAR*(1-rho*rho)
    if s.mean.shape[1] == d+3:
        c, b = rot(dt, period)
        for a in (s.mean, s.cov, s.cov.transpose(0, 2, 1)):
            co, si = (c, b) if a.ndim == 2 else (c[:, None], b[:, None])
            p, q = a[:, -2], a[:, -1]
            p[:], q[:] = co*p-si*q, si*p+co*q
    s.clock[:] = stop


def teach(s: State, period: float, lesson: Samples, labels: np.ndarray) -> np.ndarray:
    """Mutate only a shadow. Return each person's paid pre-projection parameter path."""
    n, t, d = lesson.x.shape
    checked(s.mean.shape in ((n, d+1), (n, d+3)) and (lesson.clock[:, 0] > s.clock).all()
            and labels.shape == (n, t) and np.isin(labels, [0, 1]).all(), "new teaching rows")
    path = np.zeros(n)
    z = np.zeros_like(s.mean)
    z[:, d:d+2] = 1.
    for j in range(t):
        _advance(s, d, lesson.clock[:, j], period)
        z[:, :d] = lesson.x[:, j]
        v = np.einsum("nij,nj->ni", s.cov, z)
        gain = v/(1.+(v*z).sum(1, keepdims=True))
        innovation = labels[:, j]-lesson.base[:, j]-(z*s.mean).sum(1)
        step = gain*innovation[:, None]
        path += np.linalg.norm(step, axis=1)
        s.mean += step
        s.cov -= gain[:, :, None]*v[:, None, :]
    checked(np.isfinite(s.mean).all() and np.isfinite(s.cov).all(), "finite filter")
    return path


def forecast(s: State, period: float, sample: Samples, long_term: bool = False) -> np.ndarray:
    """Unclipped forecast. Retrospective probes suppress the OU bias, even for old anchors."""
    d = sample.x.shape[2]
    dt = sample.clock-s.clock[:, None]
    value = sample.base+np.einsum("nd,nqd->nq", s.mean[:, :d], sample.x)
    if not long_term:
        checked((dt > 0).all(), "future query must be strictly later than teaching")
        value += s.mean[:, d:d+1]*np.exp(-dt/DECAY)
    if s.mean.shape[1] == d+3:
        c, b = rot(dt, period)
        value += c*s.mean[:, -2:-1]-b*s.mean[:, -1:]
    return value


def protect(shadow: State, period: float, root: State, anchors: Samples,
            original: np.ndarray) -> np.ndarray:
    """Largest feasible interpolation in long-term parameter space, one scalar per person."""
    d = anchors.x.shape[-1]
    before = np.abs(original-.5)
    side = np.sign(original-.5)
    after = side*(forecast(shadow, period, anchors, True)-.5)
    bind = (before >= .05) & (after < .025)
    limits = np.divide(before-.025, before-after, where=bind, out=np.ones_like(after))
    alpha = limits.min(1)
    checked(np.all((alpha >= 0) & (alpha <= 1)), "feasible interpolation")
    shadow.mean[:, :d] = root.mean[:, :d]+alpha[:, None]*(
        shadow.mean[:, :d]-root.mean[:, :d])
    shadow.mean[:, d+1:] *= alpha[:, None]
    return alpha


def decide(incumbent: np.ndarray, shadow: np.ndarray, labels: np.ndarray, active: np.ndarray,
           present: np.ndarray, blocked: np.ndarray | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shapes [N,2], [N,K,2], [N,2], [N], [N,K]. No blind outcomes in this API."""
    n, k = present.shape
    checked(incumbent.shape == labels.shape == (n, 2) and shadow.shape == (n, k, 2)
            and np.isin(labels, [0, 1]).all() and np.isfinite(shadow).all()
            and np.isfinite(incumbent).all() and active.shape == (n,)
            and ((active >= 0) & (active < k)).all()
            and present[np.arange(n), active].all(), "admission inputs")
    gain = (incumbent[:, None]-labels[:, None])**2-(shadow-labels[:, None])**2
    same = np.arange(k) == active[:, None]
    fee = np.where(same, 0., np.where(present, .0005, .001))
    avg = gain.mean(2)
    score = avg-.25*np.abs(gain[:, :, 0]-gain[:, :, 1])/2-fee
    row = np.arange(n)
    if blocked is not None:
        checked(blocked.shape == (n,) and np.isin(blocked, np.arange(4)).all(), "blocking action")
        kind = np.where(same, 1, np.where(present, 2, 3))
        score[kind == blocked[:, None]] = -np.inf
    pick = score.argmax(1)
    pick = np.where(score[row, active] == score[row, pick], active, pick)
    action = np.where(score[row, pick] <= 0, 0, np.where(pick == active, 1,
                      np.where(present[row, pick], 2, 3)))
    return np.where(action == 0, active, pick), action, avg


@dataclass
class Bank:
    """Packed resident states per slot. Absent people consume only a Boolean flag."""

    root: State
    extra: float | None
    active: np.ndarray
    present: np.ndarray
    saved: list[State]

    @classmethod
    def create(cls, root: State, k: int, fixed: bool, extra: float | None) -> Bank:
        checked(k in (1, 3), "number of slots")
        n = len(root.clock)
        slots = np.full((n, k), fixed, dtype=bool)
        slots[:, 0] = True
        return cls(root, extra, np.zeros(n, np.int64), slots,
                   [start(subset(root, slot), extra) for slot in slots.T])

    def shadow(self, j: int) -> State:
        s = start(self.root, self.extra)
        patch(s, self.present[:, j], self.saved[j])
        return s

    def read(self, probe: Samples, old: bool = False) -> np.ndarray:
        """Only one resident branch is evaluated per person."""
        out = np.empty_like(probe.base, dtype=float)
        for j, s in enumerate(self.saved):
            match = self.active == j
            if match.any():
                state = subset(s, match[self.present[:, j]])
                film = Samples(probe.x[match], probe.clock[match], probe.base[match])
                out[match] = forecast(state, PERIODS[j], film, old)
        return out

    def commit(self, shadows: list[State], chosen: np.ndarray, action: np.ndarray,
               keep_losers: bool) -> np.ndarray:
        """Optionally retain shadow steps in existing slots. A freeze preserves the active state."""
        modified = np.zeros_like(self.present)
        for j, trial in enumerate(shadows):
            take = (chosen == j) & (action != 0)
            if keep_losers:
                take |= self.present[:, j] & ((self.active != j) | (action != 0))
            keep = self.present[:, j] & ~take
            new = self.present[:, j] | take
            saved = subset(trial, new)
            patch(saved, keep[new], subset(self.saved[j], keep[self.present[:, j]]))
            self.saved[j] = saved
            self.present[:, j] = new
            modified[:, j] = take
        self.active = chosen.copy()
        checked(self.present[np.arange(len(chosen)), chosen].all(), "missing active expert")
        return modified

    def nbytes(self) -> int:
        return self.present.nbytes+self.active.nbytes+sum(payload(s) for s in self.saved)

