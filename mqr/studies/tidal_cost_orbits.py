"""Exact compression of E30's legal-candidate table by the action of the D4 group."""
from functools import lru_cache

import numpy as np

from mqr.studies.dune_agent import IMAGE, MUL
from mqr.studies.reef_guided import DISTANCES


class PackedVotes:
    """Store one packed vote row per orbit. Never rotate the board or the tie-breaking rule."""

    def __init__(self, a: np.ndarray, b: np.ndarray):
        reps, inverse = np.unique(IMAGE.min(axis=0), return_inverse=True)
        self.slot = inverse.astype(np.uint8)
        self.rotation = (IMAGE[:, reps[inverse]] == np.arange(100)).argmax(axis=0).astype(np.uint8)
        self.permute = np.array([[sum(((v >> MUL[i][r]) & 1) << i for i in range(8))
                                  for v in range(256)] for r in range(8)], dtype=np.uint8)
        self.values = np.zeros((len(reps), len(a)), dtype=np.uint8)
        for i in range(8):
            d = DISTANCES[IMAGE[i, reps]]
            self.values |= (d[:, b] < d[:, a]).astype(np.uint8) << i

    def __getitem__(self, key: int | tuple[int, int]) -> np.ndarray | np.uint8:
        ref, idx = key if isinstance(key, tuple) else (key, slice(None))
        return self.permute[self.rotation[ref], self.values[self.slot[ref], idx]]

    @property
    def nbytes(self) -> int:
        return self.values.nbytes+self.slot.nbytes+self.rotation.nbytes+self.permute.nbytes


@lru_cache(maxsize=1)
def packed_table() -> tuple[np.ndarray, np.ndarray, PackedVotes]:
    """Equivalent endpoint arrays and lazily permuted vote rows for all 100 points."""
    a, b = (arr.astype(np.uint8) for arr in np.triu_indices(100, 1))
    return a, b, PackedVotes(a, b)
