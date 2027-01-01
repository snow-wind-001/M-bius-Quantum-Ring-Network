"""Keep an observed reference wording until the next archive, with no task IDs."""
from __future__ import annotations

import numpy as np

from mqr.studies.relay_route import ContextSession
from mqr.studies.relay_student import Query


class ReferenceSession(ContextSession):
    """Use the last paid example of the first utterance as the protection window.

    With a gate still being trained all gate choices are needed. Save checkpoints
    between lessons only, after this transient window has been consumed.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference = None
        self.peak_bytes = 0

    def _protection_window(self, states: dict[int, np.ndarray], query: Query, y: np.ndarray) -> tuple:
        return self.reference

    def observe(self, states: dict[int, np.ndarray], query: Query, signed: np.ndarray) -> None:
        super().observe(states, query, signed)
        if self.reference is None or np.array_equal(query.cue, self.reference[1].cue):
            g = self.student.search
            selected = g.gates if g.probes else (g.selected,)
            keep = {k: states[k].copy() for k in selected}
            q = Query(query.cue.copy(), query.bias, query.scale)
            self.reference = (keep, q, signed.copy())
            size = sum(s.nbytes for s in keep.values())+q.cue.nbytes+signed.nbytes+16
            self.peak_bytes = max(self.peak_bytes, size)

    def archive(self, states: dict[int, np.ndarray], query: Query, y: np.ndarray,
                pre_linear: np.ndarray) -> None:
        """Keep direction discovery on the original last window, change protection only."""
        if self.reference is None:
            raise RuntimeError('No paid primary reference')
        super().archive(states, query, y, pre_linear)
        self.reference = None

    def dump(self) -> bytes:
        if self.reference is not None:
            raise RuntimeError('Finish archiving the lesson before taking a checkpoint')
        return super().dump()
