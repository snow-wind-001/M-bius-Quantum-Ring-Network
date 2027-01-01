"""E36B. Before requesting a rank, score the local log-volume change on ker(C)."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import L, R, require
from mqr.studies.cove_engine import D, Student, complement, dense, gradient


class Query:
    """Use the student's fitted precision and only its paid cards. No examination labels."""

    def __init__(self, student: Student) -> None:
        require(student.old is not None, 'source task incomplete')
        self.student = student
        self.z = complement(student.fixed)
        self.refresh()

    def refresh(self) -> None:
        """Recompute target curvature at the current prefix optimum after each purchase."""
        s = self.student
        h = dense(s.compact)
        if s.cards:
            _, h = gradient(s.w, s.center, h, *s.pairs())
        self.h = self.z.T @ h @ self.z
        self.logdet = float(np.linalg.slogdet(self.h)[1])
        self.updates = s.updates

    def score(self, x: np.ndarray) -> float:
        """A local D-optimal design proxy, computed on one [16,106] legal menu."""
        require(x.shape == (16, D) and self.student.updates == self.updates, 'stale score')
        f = x[R] - x[L]
        p = .5 * (1. - np.tanh(2. * (f @ self.student.w)))
        a = f @ self.z
        t = self.h + (a.T * (p * (1. - p))) @ a / 120.
        sign, logdet = np.linalg.slogdet(t)
        gain = float(logdet - self.logdet)
        require(sign > 0. and np.isfinite(gain) and gain >= -1.e-10, 'curvature')
        return max(0., gain)

    def size(self) -> int:
        return self.h.nbytes + self.z.nbytes + 8
