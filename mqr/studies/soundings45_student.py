"""E45. Choose a question for its predicted effect on other actions in this menu."""
from __future__ import annotations

import numpy as np

from mqr.studies.crossing42_student import L, R, gain, probability, require
from mqr.studies.quay44_student import Archive, Fresh, Table


def actions(delta: np.ndarray, p: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """All pair choices under one or more [6] distributions, [..., pairs]."""
    gap = (p[..., :3] - p[..., 3:]) @ delta.T
    return np.where(np.abs(gap) <= 1.e-12, tie, gap > 0.)


def action_gain(delta: np.ndarray, p: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """[M,3], [6], [M] -> M pre-answer scores, excluding each question itself.

    The target is agreement with a conditionally independent future answer on
    another public pair. It uses our actual smoothed update and linear action.
    Negative improvements are possible. No additional teacher labels are used.
    """
    n = len(delta)
    require(delta.shape == (n,3) and n > 1 and tie.shape == (n,) and p.shape == (6,)
            and np.isfinite(delta).all() and p.min() >= 0 and abs(p.sum()-1.) < 1.e-9,
            'invalid action forecast')
    q = probability(delta)
    old = actions(delta, p, tie).astype(float)
    gain_by_target = np.zeros((n, n))
    for likelihood in (q, 1.-q):
        joint = likelihood * p
        post = .997 * joint / joint.sum(1, keepdims=True) + .003/6.
        gain_by_target += (actions(delta, post, tie) - old) * (joint @ (2*q-1.).T)
    np.fill_diagonal(gain_by_target, 0.)
    return gain_by_target.sum(1) / (n-1)


class Decide:
    """Match the four-answer baseline exactly apart from which paid pairs to buy."""

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        selection = super().choose(x, pts, review)
        if review is not None or not selection[2]:
            return selection
        delta = x[R] - x[L]
        ids = np.asarray(pts)
        tie = ids[R] < ids[L]
        scores = action_gain(delta, self.post, tie) + .02 * gain(delta, self.post)
        k = int(scores.round(10).argmax())
        return [int(L[k]),int(R[k])], int(actions(delta, self.post, tie)[k]), True, float(scores[k])


class ActiveMemory(Decide, Archive):
    """Read a protected orthogonal archive with deferred three-source credit."""


class Explicit(Decide, Table):
    """Direct-table control with three parallel credit updates."""


class ActiveFresh(Decide, Fresh):
    """No inherited prior, with identical action-aware acquisition and review."""


def actor(mode: str, direct: bool = False) -> Archive | Table | Fresh:
    """Matched 2 x 2 design (inheritance, action-aware acquisition)."""
    require(mode in ('memory','fresh','joint','reset'), 'unknown policy')
    if mode in ('fresh','reset'):
        student = (ActiveFresh if mode == 'fresh' else Fresh)('solo',direct=direct)
    else:
        compact, table = (ActiveMemory, Explicit) if mode == 'memory' else (Archive, Table)
        student = table(direct=True) if direct else compact()
        student.policy = 'solo'
    student.question = 'joint'
    return student
