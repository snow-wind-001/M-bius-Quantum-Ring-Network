"""First-window contrast using only the previous student's 32 signed predictions."""
from __future__ import annotations

import numpy as np

from mqr.studies.tide_filter import FIRST, SECOND, TRI, Tracker, Trial, products


def contrast(bits: np.ndarray, index: int) -> np.ndarray | None:
    """Flip both varying columns in each predicted slot. No given column semantics."""
    if (not isinstance(bits, np.ndarray) or bits.shape != (32, 5, 4)
            or bits.dtype.kind not in 'fi' or not np.isin(bits, (-1, 1)).all()
            or not 0 <= index < len(TRI)):
        raise ValueError('Expected 32 signed five-block observations and a product column')
    varying = np.any(bits != bits[:1], axis=0)
    if not np.all(varying.sum(1) == 2):
        return None
    desired = np.zeros_like(varying)
    slots = TRI[index]//4
    desired[slots] = varying[slots]
    valid = np.all((bits[FIRST] != bits[SECOND]) == desired, axis=(1, 2))
    if not valid.any():
        return None
    i = int(valid.argmax())
    return np.array([FIRST[i], SECOND[i]])


class ChallengeTrial(Trial):
    """Only the initial purchase mask and, optionally, the minimum budget change."""

    def __init__(self, weights: np.ndarray, reference: np.ndarray, minimum_four: bool):
        super().__init__('active', weights, reference)
        self.minimum_four = minimum_four
        self.directed = False

    def offer(self, bits: np.ndarray, lottery: np.ndarray) -> tuple:
        # Compute the common active fallback. No action or request has left the
        # student yet. The initial action is the native bias on all 32 rows.
        prediction, ids = super().offer(bits, lottery)
        if self.window == 0:
            pair = contrast(bits, int(self.p.argmax()))
            if pair is not None:
                ids = pair
                self.pending = products(bits)[ids].copy()
                self.directed = True
        return prediction, ids

    def feedback(self, y: np.ndarray) -> None:
        super().feedback(y)
        if self.minimum_four and self.n < 4:
            self.stop = False


class ChallengeTracker(Tracker):
    def __init__(self, minimum_four: bool):
        super().__init__('active')
        self.minimum_four = minimum_four
        self.directed = False

    def start(self, reference: np.ndarray) -> Trial:
        if self.busy is not None:
            raise RuntimeError('A question is already open')
        self.busy = ChallengeTrial(self.weights(), reference, self.minimum_four)
        return self.busy

    def finish(self, trial: ChallengeTrial) -> None:
        super().finish(trial)
        self.directed = trial.directed
