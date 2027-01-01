"""Per-person temporal prediction with eight exposures and a carried residual filter."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.harbor_natural import checked, diagonal


def spacing(k: int) -> np.ndarray:
    """Return the k fixed 1-based slots ceil(8*i/k) as a Boolean vector."""
    checked(isinstance(k, int) and 0 <= k <= 8, "per-stage label budget")
    take = np.zeros(8, dtype=bool)
    if k:
        take[(8*np.arange(1, k+1)-1)//k] = True
    return take


def history(x: np.ndarray, time: np.ndarray, bought: np.ndarray,
            residuals: np.ndarray) -> np.ndarray:
    """Store only paid residuals, in chronological order after 8 orthogonal shift writes."""
    n, t = time.shape
    checked(t == 8 and x.shape[:2] == bought.shape == (n, t)
            and bought.dtype.kind == "b" and residuals.shape == (bought.sum(),)
            and np.all(np.diff(time, axis=1) >= 0) and np.isfinite(residuals).all(),
            "eight exposures and paid residuals")
    paid = np.zeros_like(time, dtype=float)
    paid[bought] = residuals
    ring = np.zeros((n, t, x.shape[2]+3))
    for j in range(t):
        ring = np.roll(ring, 1, axis=1)
        ring[:, 0, :-3] = x[:, j]
        ring[:, 0, -3] = time[:, j]
        ring[:, 0, -2] = paid[:, j]
        ring[:, 0, -1] = bought[:, j]
    return ring[:, ::-1]


@dataclass
class State:
    """Mean [N,D], covariance [N,D,D] and last support time [N]."""

    mean: np.ndarray
    cov: np.ndarray
    clock: np.ndarray


def adapt(marks: np.ndarray, params: tuple, past: State | None = None,
          remove: str = "none") -> tuple[State, dict]:
    """Update on one paid support buffer. Reading a past state never mutates it."""
    n, ticks, width = marks.shape
    checked(ticks == 8 and remove in ("none", "cov", "mean") and params[-1] > 0
            and params[3] >= 0 and np.isfinite(marks).all()
            and np.all(np.isin(marks[:, :, -1], (0., 1.)))
            and np.all(marks[:, :, -2][marks[:, :, -1] == 0] == 0),
            "filter inputs")
    prior = np.r_[diagonal(width-3, params), params[3]]
    d = len(prior)
    if past is not None:
        checked(past.mean.shape == (n, d) and past.cov.shape == (n, d, d)
                and past.clock.shape == (n,), "carried shape")
    m = np.zeros((n, d)) if past is None or remove == "mean" else past.mean.copy()
    c = (np.tile(np.diag(prior), (n, 1, 1))
         if past is None or remove == "cov" else past.cov.copy())
    clock = marks[:, 0, -3] if past is None else past.clock
    path = np.zeros(n)
    steps = np.zeros(n, dtype=int)
    for j in range(ticks):
        row = marks[:, j]
        dt = row[:, -3]-clock
        checked(np.all(dt >= 0) and (past is None or j or np.all(dt > 0)),
                "strictly later phase")
        rho = np.exp(-dt/params[-1])
        m[:, -1] *= rho
        c[:, -1, :] *= rho[:, None]
        c[:, :, -1] *= rho[:, None]
        c[:, -1, -1] += params[3]*(1-rho**2)
        x = np.column_stack((row[:, :-3], np.ones(n)))
        v = np.einsum("nij,nj->ni", c, x)
        gain = v*(row[:, -1]/(1.+np.sum(v*x, axis=1)))[:, None]
        delta = gain*(row[:, -2]-np.sum(x*m, axis=1))[:, None]
        m += delta
        c -= gain[:, :, None]*v[:, None, :]
        path += np.linalg.norm(delta, axis=1)
        steps += (delta != 0).any(1)
        clock = row[:, -3]
    checked(np.isfinite(m).all() and np.isfinite(c).all(), "non-finite update")
    return State(m, c, clock.copy()), dict(mean_path=float(path.mean()), steps=int(steps.sum()),
                                           paid=int(marks[:, :, -1].sum()))


def allowance(state: State, second: np.ndarray, params: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-person purchase counts using the static posterior before this phase."""
    d = state.mean.shape[1]-1
    checked(second.shape == (d, d) and state.cov.shape == (len(state.mean), d+1, d+1),
            "exposure moment shape")
    initial = diagonal(d, params) @ np.diag(second)
    checked(initial > 0, "degenerate prior")
    ratio = np.einsum("nij,ji->n", state.cov[:, :d, :d], second)/initial
    checked(np.all((ratio >= -1.e-10) & (ratio <= 1.+1.e-10)), "uncertainty bounds")
    ratio = ratio.clip(0., 1.)
    return np.ceil(8*ratio**(1/3)).astype(int), ratio
