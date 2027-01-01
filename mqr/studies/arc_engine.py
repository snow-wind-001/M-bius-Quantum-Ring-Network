"""E31 ridge ranking on paid comparisons with exact score constraints."""
from __future__ import annotations

import numpy as np

from mqr.studies.tidal_engine import prior, require

DIM = 129
WIDTH = 16
RIDGE = 2.
L, R = np.triu_indices(WIDTH, 1)


def rank_receipt(values: list) -> list:
    """Return 16 four-bit ranks. No probability or unselected point is needed."""
    require(len(values) == WIDTH and np.isfinite(values).all(), 'bad policy')
    return np.unique(values, return_inverse=True)[1].tolist()


def initial() -> np.ndarray:
    """The same public shape score for all arms, scaled for ±1 regression."""
    v = np.zeros(DIM)
    v[:73] = prior(73) / 4.
    return v


def features(rows: np.ndarray, mute: bool = False) -> np.ndarray:
    """Copy [16,129] point rows. Optionally remove all eight-step channels."""
    x = rows.astype(float, copy=True)
    require(x.shape == (WIDTH, DIM), 'point features')
    if mute:
        x[:, 19:23], x[:, 72], x[:, -12:-2] = 0., 0., 0.
    return x


class Ranker:
    """Sufficient statistics of strict comparisons and at most three old scores."""

    def __init__(self):
        self.w = initial()
        self.precision = RIDGE * np.eye(DIM)
        self.rhs = RIDGE * self.w
        self.history = []
        self.fixed = np.empty((0, DIM))
        self.targets = np.empty(0)
        self.changed = False
        self.peak = self.size()
        self.drift = 0.
        self.updates = 0

    def size(self) -> int:
        """Live numeric arrays, excluding temporary workspaces and logs."""
        return (sum(v.nbytes for v in (self.precision, self.w, self.rhs, self.fixed, self.targets))
                + sum(x.nbytes + 1 for x, _ in self.history))

    def switch(self, protect: bool = True) -> None:
        """Fix correct source comparisons closest to the final decision boundary."""
        require(not self.changed, 'second switch')
        if protect:
            valid = [x for x, y in self.history if (x @ self.w) * y > 0.]
            for x in sorted(valid, key=lambda row: abs(row @ self.w)):
                test = np.vstack((self.fixed, x))
                if np.linalg.cond(test) < 1.e4:
                    self.fixed = test
                if len(self.fixed) == 3:
                    break
            self.targets = self.fixed @ self.w
        self.peak = max(self.peak, self.size())
        self.changed = True
        self.history.clear()

    def propose(self, x: np.ndarray, pair: list) -> tuple:
        """Select one of the first two legal moves before any verdict is seen."""
        score = float((x[1] - x[0]) @ self.w)
        return int(score > 0. or (score == 0. and pair[1] < pair[0])), score

    def learn(self, x: np.ndarray, receipt: list | int) -> float:
        """Only a paid ordinal card or one ternary judgment may enter here."""
        if isinstance(receipt, int):
            require(receipt in (-1, 0, 1), 'label')
            target = np.array([receipt])
        else:
            y = np.asarray(receipt)
            require(y.shape == (WIDTH,) and np.array_equal(np.unique(y), np.arange(y.max()+1))
                    and y.dtype.kind in 'iu', 'ranks')
            target = np.sign(y[R].astype(int) - y[L].astype(int))
        if not self.changed and target[0]:
            self.history.append((x[1] - x[0], int(target[0])))
        self.peak = max(self.peak, self.size())
        nz = np.flatnonzero(target)
        if len(nz) == 0:
            return 0.
        f = x[R[nz]] - x[L[nz]]
        self.precision += f.T @ f / len(target)
        self.rhs += target[nz] @ f / len(target)
        result = np.linalg.solve(self.precision, np.column_stack((self.rhs, self.fixed.T)))
        w, rays = result[:, 0].copy(), result[:, 1:]
        if len(self.fixed):
            w -= rays @ np.linalg.solve(self.fixed @ rays, self.fixed @ w - self.targets)
            self.drift = max(self.drift, float(np.abs(self.fixed @ w - self.targets).max()))
            require(self.drift < 1.e-9, 'protected score drift')
        step = float(np.linalg.norm(w - self.w))
        self.w = w
        self.updates += 1
        return step
