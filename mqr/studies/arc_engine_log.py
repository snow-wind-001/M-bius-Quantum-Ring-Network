"""Second E31 cohort. One online Newton step per paid comparison card."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import DIM, L, R, WIDTH, Ranker, initial, require


class LogRanker(Ranker):
    """With frozen features, project Newton steps onto old score level sets."""

    def __init__(self):
        super().__init__()
        self.w = initial()*4.
        self.precision = .2 * np.eye(DIM)
        self.rhs.fill(0.)

    def learn(self, x: np.ndarray, receipt: list | int) -> float:
        """One gradient and Fisher matrix from the current [16,129] card only."""
        if isinstance(receipt, int):
            require(receipt in (-1, 0, 1), 'label')
            target = np.array([receipt])
        else:
            y = np.asarray(receipt)
            require(y.shape == (WIDTH,) and np.array_equal(np.unique(y), np.arange(y.max()+1))
                    and y.dtype.kind in 'iu', 'ranks')
            target = np.sign(y[R].astype(int)-y[L].astype(int))
        if not self.changed and target[0]:
            self.history.append((x[1]-x[0], int(target[0])))
        self.peak = max(self.peak, self.size())
        nz = np.flatnonzero(target)
        if len(nz) == 0:
            return 0.
        f = x[R[nz]]-x[L[nz]]
        q = 1./(1.+np.exp(-(f @ self.w).clip(-60., 60.)))
        self.precision += f.T @ ((q*(1.-q))[:, None]*f)/len(target)
        self.rhs = ((target[nz] > 0)-q) @ f/len(target)
        result = np.linalg.solve(self.precision, np.column_stack((self.rhs, self.fixed.T)))
        step, rays = result[:, 0].copy(), result[:, 1:]
        if len(self.fixed):
            step -= rays @ np.linalg.solve(self.fixed @ rays, self.fixed @ step)
        before = self.w
        self.w = self.w+step
        if len(self.fixed):
            self.drift = max(self.drift, float(np.abs(self.fixed @ self.w - self.targets).max()))
            require(self.drift < 1.e-9, 'protected score drift')
        self.updates += 1
        return float(np.linalg.norm(self.w-before))
