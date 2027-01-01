"""Optional E14 readout that preserves every pairwise score gap on admitted questions."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoy_query import Reader


def residual(v: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
    """Twice reorthogonalize a [d] vector against an orthonormal row basis."""
    out = v.copy()
    if basis:
        q = np.stack(basis)
        for _ in range(2):
            out -= (q @ out) @ q
    return out


def extend(basis: list[np.ndarray], features: np.ndarray, first: int) -> list[np.ndarray]:
    """Return only independent new directions from all winner-minus-other rows [k,d]."""
    added = []
    for row in features:
        diff = features[first]-row
        v = residual(diff, basis+added)
        length = np.linalg.norm(v)
        if length > 1.e-11*max(1., np.linalg.norm(diff)):
            added.append(v/length)
    return added


class TopGuard(Reader):
    """Use a protected orthonormal basis. Optional fixed timing is for paired replay only."""

    def __init__(self, fixed_clock: bool = False):
        # The parent applies existing constraints and updates the metric in free mode,
        # but leaves new admissions to this subclass.
        super().__init__('free')
        self.fixed_clock = fixed_clock

    def settle(self, correct: bool, *, admit: bool | None = None) -> dict:
        """Settle a single paid bit. Anchor the entire post-update score order on admission."""
        if self.pending is None or type(correct) is not bool:
            raise ValueError('One committed Boolean verdict needed')
        if (self.fixed_clock and type(admit) is not bool) or (not self.fixed_clock and admit is not None):
            raise ValueError('Fixed replay requires an explicit decision, online mode forbids it')
        x, scores, _, pick = self.pending
        block = self.clock//8
        out = super().settle(correct)
        if not self.fixed_clock:
            admit = False
            if self.block!=block and correct and out['compatible']==1 and len(x)>1:
                scores[pick] = -np.inf
                v = x[pick] - x[scores.argmax()]
                admit = bool(np.linalg.norm(residual(v,self.anchors))>.001)
        added = []
        if admit:
            self.block = block
            first = int((x @ self.w).argmax())
            added = extend(self.anchors, x, first)
            self.anchors.extend(added)
            self.values.extend(float(u @ self.w) for u in added)
        return dict(**(out | {'anchors':len(self.anchors)}), enrolled=bool(admit),
                    added=len(added))
