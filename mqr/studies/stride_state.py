"""E11. Preserve folded E10 A/B/C and write optional D/E phase states online."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from mqr.studies.orbit_state import Encoder as OrbitEncoder, Frame as OrbitFrame
from mqr.studies.orbit_student import Orbit


@dataclass(frozen=True)
class Frame:
    """Old E10 frame and signed [N,5,4] outputs with missing slots set to zero.

    Byte counts are per row, except decode_shared_bytes, which is per batch.
    """

    old: OrbitFrame
    bits: np.ndarray
    state_bytes: int
    peak_bytes: int
    dense: int

    @property
    def base(self) -> np.ndarray:
        """The original [N,2,D] A state, shared with the old frame."""
        return self.old.base

    @property
    def output_bytes(self) -> int:
        return self.old.output_bytes + self.bits.nbytes//len(self.bits)

    @property
    def write_bytes(self) -> int:
        return self.old.write_bytes

    @property
    def decode_bytes(self) -> int:
        return self.old.decode_bytes

    @property
    def decode_shared_bytes(self) -> int:
        return self.old.decode_shared_bytes


class Encoder:
    """Slots are selected before a question arrives. No labels are consumed."""

    def __init__(self, parent: Orbit, event: np.ndarray):
        if not isinstance(parent, Orbit) or not parent.folded or parent.stored != {0, 1, 2}:
            raise ValueError("Expected a folded three-slot E10 student")
        self.old = OrbitEncoder(parent.source.book, event)
        self.event = self.old.event

    def encode(self, moves: np.ndarray, slots: tuple[int, ...] = (0, 1, 2, 3, 4)) -> Frame:
        """Consume integer histories [N,T] with T even and at least 20."""
        x = np.asarray(moves)
        if (x.ndim != 2 or not len(x) or x.shape[1] < 20 or x.shape[1] % 2
                or x.dtype.kind not in "iu"):
            raise ValueError("Expected nonempty integer histories of even length >= 20")
        if (not isinstance(slots, tuple) or not all(
                isinstance(k, Integral) and not isinstance(k, bool) and 0 <= k < 5 for k in slots)
                or len(set(slots)) != len(slots) or not {0, 1, 2}.issubset(slots)):
            raise ValueError("Select distinct slots A/B/C and optionally D or E")
        # Count the entire reservation, including idle slots before their gates open.
        n, width = len(x), self.event.shape[2]
        extra = {k: np.zeros((n, 2, width), dtype=self.event.dtype) for k in slots if k >= 3}
        old = self.old.encode(x[:, :12], (0, 1, 2), compact=True)
        for t, point in enumerate(x[:, 12:].T, 12):
            if point.min() < 0 or point.max() >= 100:
                raise ValueError("Point outside the 10x10 board")
            slot, local = divmod(t, 4)
            if slot in extra:
                # J^4 = I. In initial-clock coordinates each gate uses -,-,+,+.
                channel = local % 2
                row = extra[slot][:, channel]
                write = np.subtract if local < 2 else np.add
                write(row, self.event[channel, point], out=row)
        bits = np.zeros((n, 5, 4), dtype=np.int64)
        bits[:, :3] = old.bits
        for k, state in extra.items():
            bits[:, k] = self.old.book.bits(state)
        size = sum(state.nbytes for state in extra.values())//n
        return Frame(old=old, bits=bits, state_bytes=old.state_bytes+size,
                     peak_bytes=old.peak_bytes+size, dense=old.dense+len(extra))
