"""A paid two-verdict readout over frozen candidate policies. No option labels."""
from __future__ import annotations
import numpy as np


def probability(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max())
    return z / z.sum()


class Router:
    """Online marginal-likelihood ascent with a uniform prior over available choices."""

    def __init__(self, dim: int):
        self.w = np.zeros(dim)
        self.pending = None
        self.paid = 0

    def choose(self, features: np.ndarray) -> int:
        return int((features @ self.w).argmax())

    def offer(self, features: np.ndarray, actions: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Commit all 32 predictions. Save counterfactuals on two paid rows only."""
        if self.pending is not None:
            raise RuntimeError('Unsettled transaction')
        if (features.ndim != 2 or features.shape[1] != len(self.w)
                or not np.isfinite(features).all() or not 2 <= len(features) <= 4
                or actions.shape != (len(features), 32) or not np.all(np.abs(actions) == 1)
                or rows.shape != (2,) or rows.dtype.kind not in 'iu' or not 0 <= rows[0] < rows[1] < 32):
            raise ValueError('Expected 2 to 4 policies, 32 signed rows, two distinct paid rows')
        j = self.choose(features)
        self.pending = features.copy(), actions[:,rows].copy(), j
        return actions[j].copy()

    def feedback(self, verdicts: list[bool]) -> int:
        """Return the number of old candidate policies compatible with both purchases."""
        if self.pending is None:
            raise RuntimeError('Commit first')
        v = np.asarray(verdicts)
        if v.shape != (2,) or v.dtype.kind != 'b':
            raise ValueError('Two Boolean verdicts required')
        f, x, j = self.pending
        y = np.where(v, x[j], -x[j])
        miss = (x != y).sum(1)
        prior = f @ self.w
        self.w += 2 * (probability(prior - np.log(19.) * miss) - probability(prior)) @ f
        self.pending = None
        self.paid += 2
        return int((miss == 0).sum())
