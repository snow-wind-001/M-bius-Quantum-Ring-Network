"""Periodic local checks for opt-in conventions under silent change."""
from __future__ import annotations

import numpy as np

from mqr.studies.cove_query import _hypotheses, Offer


def family(field: int, text: str, x: np.ndarray) -> tuple[int, tuple[int, int]]:
    """Route to a pair by maximum class mass. No teacher label enters this calculation."""
    axes, prior = _hypotheses(field, text, x)
    idx = int(prior.argmax())
    return (3 if field else idx), (int(axes[0, idx]), int(axes[-1, idx]))


class AuditedProfile:
    """Three four-bit masks plus a pending offer. Instantiate separately per coach."""

    def __init__(self, mode: str = 'alternate'):
        if mode not in ('first', 'alternate', 'always'):
            raise ValueError(mode)
        self.mode = mode
        self.bits = self.known = self.parity = self.paid = 0
        self.slot = self.pending = None

    def predict(self, field: int, text: str, x: np.ndarray) -> int:
        """Only committed preferences, defaulting to interpretation zero if unseen."""
        slot, pair = family(field, text, x)
        return pair[(self.bits >> slot) & 1]

    def begin(self, field: int, text: str, x: np.ndarray) -> int:
        """Return the pre-update address and schedule a check using local counts."""
        if self.slot is not None:
            raise RuntimeError('Finish previous opportunity first')
        self.slot, self.pair = family(field, text, x)
        mask = 1 << self.slot
        self.before = (self.bits >> self.slot) & 1
        self.check = (not self.known & mask or self.mode == 'always' or
                      self.mode == 'alternate' and bool(self.parity & mask) == (self.slot % 2 == 0))
        return self.pair[self.before]

    def offer(self, decisions: np.ndarray) -> Offer | None:
        """Choose a distinguishing row from a binary [n,6] menu before any teacher answer."""
        if self.slot is None or self.pending is not None:
            raise RuntimeError('No open opportunity or a pending question')
        values = np.asarray(decisions)
        if (values.ndim != 2 or values.shape[1] != 6 or not len(values)
                or not ((values == 0) | (values == 1)).all()):
            raise ValueError('Expected binary rows with six columns')
        if not self.check:
            return None
        first, second = self.pair
        choices = np.flatnonzero(values[:, first] != values[:, second])
        if not len(choices):
            return None
        i = int(choices[0])
        self.pending = int(values[i, first])
        return Offer(i, self.pending ^ self.before)

    def answer(self, choice: int) -> None:
        """Exactly one addressed bit can change per valid distinguishing receipt."""
        if self.pending is None or type(choice) is not int or choice not in (0, 1):
            raise ValueError('No pending question or invalid answer')
        mask = 1 << self.slot
        self.bits = (self.bits & ~mask) | ((self.pending ^ choice) << self.slot)
        self.known |= mask
        self.paid += 1
        self.pending = None
        self.check = False

    def close(self) -> int:
        if self.slot is None or self.pending is not None:
            raise RuntimeError('No opportunity to close or an unanswered question')
        mask = 1 << self.slot
        self.parity ^= mask
        self.slot = None
        return self.pair[int(bool(self.bits & mask))]
