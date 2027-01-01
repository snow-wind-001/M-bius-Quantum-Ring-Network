"""Only vary the prior axis or the phrase-to-address grouping of E32C fixed share."""

from __future__ import annotations

import numpy as np

from mqr.studies.loom_filter import D, WIDTH
from mqr.studies.loom_shift_words import NEW_BOARD, NEW_TIME, SHIFT
from mqr.studies.loom_switch import Tracking


def by_block() -> tuple:
    """Phrase IDs in each observable slot, in alphabetical order within the slot."""
    return tuple(np.array(sorted(SHIFT.index(w) for group in block for w in group))
                 for block in (NEW_BOARD, NEW_TIME))


def perfect() -> np.ndarray:
    """Simulator-only semantic reference with no information about preferred signs."""
    address = np.full(72, -1)
    for groups in (NEW_BOARD, NEW_TIME):
        for k, group in enumerate(groups):
            for word in group:
                address[SHIFT.index(word)] = k
    assert np.all(address >= 0)
    return address


def scrambled(channels: np.ndarray, seed: int) -> np.ndarray:
    """Preserve per-slot frequencies while changing which utterances share a memory."""
    rng = np.random.default_rng(3250000+seed)
    changed = channels.copy()
    for idx in by_block():
        rows = channels[idx]
        mixed = rng.permutation(rows)
        changed[idx] = mixed
        assert np.array_equal(np.sort(rows), np.sort(mixed))
        assert not np.array_equal(rows[:,None] == rows, mixed[:,None] == mixed)
    return changed


class DirectionControl(Tracking):
    """Keep all training, gate and storage operations. Intervene only on prior direction."""

    def __init__(self, channels: np.ndarray, fixed: bool, matched: bool):
        super().__init__(channels, 'matched' if matched else 'share')
        self.fixed = fixed

    def prior(self, key: tuple) -> tuple:
        learned, counts = super().prior(key)
        if not self.fixed:
            return learned, counts
        prior = np.eye(D)
        for j, count in enumerate(counts):
            if count:
                k = self.channels[key[j]]
                a = .9*count/(count+.5)
                sl = slice(j*WIDTH, (j+1)*WIDTH)
                prior[sl,sl] *= 1-a
                prior[j*WIDTH+k,j*WIDTH+k] += WIDTH*a
                np.testing.assert_allclose(np.linalg.eigvalsh(learned[sl,sl]),
                                           np.linalg.eigvalsh(prior[sl,sl]), atol=1e-10, rtol=0)
        return prior, counts
