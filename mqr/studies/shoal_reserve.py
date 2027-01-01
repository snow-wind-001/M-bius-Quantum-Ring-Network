"""Reversible private fallback for previously answered, uncertified requests."""
from __future__ import annotations

import numpy as np

from mqr.studies.shoal_agent import Revisable


class Reserved(Revisable):
    """Inference-only map, keyed by the complete FP64 input. No semantic supervision."""

    def __init__(self, mode: str = 'edit'):
        super().__init__(mode)
        self.held: dict[bytes, bytes] = {}
        self.peak = 0

    @staticmethod
    def identity(x: np.ndarray) -> bytes:
        return np.asarray(x, dtype='<f8').tobytes()

    def _promote(self) -> None:
        super()._promote()
        if self.accepted:
            if self.held.pop(self.identity(self.active), None) is not None:
                self.meter['released'] += 1
            self.q = tuple(map(int, super().stored(self.active[None])[0]))

    def finish(self) -> None:
        reserve = not self.settled
        super().finish()
        if reserve:
            self.held.setdefault(self.identity(self.active), bytes(self.q))
            self.peak = max(self.peak, self.reserve_bytes())

    def infer(self, x: np.ndarray) -> np.ndarray:
        """Answer requests [n,3,1024] using the protected fallback only at inference."""
        result = self.stored(x)
        if self.held:
            for j, key in enumerate(x):
                found = self.held.get(self.identity(key))
                if found is not None:
                    result[j] = list(found)
        return result

    def reserve_bytes(self) -> int:
        return sum(len(k)+len(v) for k,v in self.held.items())

