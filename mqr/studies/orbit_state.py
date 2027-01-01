"""E10 causal four-event gates and an exact finite-alphabet compilation of B/C."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from mqr.studies.factor_student import Book


@dataclass(frozen=True)
class Frame:
    """A state [N,2,D], signed outputs [N,3,4] and optional byte columns [N,K].

    Byte counts are per example except decode_shared_bytes (per batch).
    state_bytes and peak_bytes count information retained across time steps.
    Output arrays and temporary decoding workspaces are charged separately.
    """

    base: np.ndarray
    bits: np.ndarray
    state_bytes: int
    peak_bytes: int
    dense: int
    packed: np.ndarray
    decode_bytes: int
    decode_shared_bytes: int
    output_bytes: int
    write_bytes: int


def _pack(signs: np.ndarray) -> np.ndarray:
    """Map four learned signs to the low nibble, first registered atom first."""
    return np.packbits(signs > 0, axis=1, bitorder="big")[:, 0] >> 4


def _unpack(code: np.ndarray) -> np.ndarray:
    shifts = np.array([3, 2, 1, 0], dtype=np.uint8)
    return 2*((code[:, None] >> shifts) & 1).astype(np.int64)-1


class Encoder:
    """Causal stream processor with a known clock and four fixed, learned readouts.

    No question, labels, rules or teacher masks are consumed here. Extra gates
    are chosen before the stream. Standby and active gates incur the same writes.
    """

    def __init__(self, book: Book, event: np.ndarray):
        if (not isinstance(book, Book) or len(book.base.atoms) != 4
                or not isinstance(event, np.ndarray) or event.ndim != 3
                or event.shape != (2, 100, book.base.width)
                or event.dtype not in (np.dtype("float32"), np.dtype("float64"))
                or not np.isfinite(event).all()):
            raise ValueError("Expected four atomic skills and finite [2,100,D] events")
        self.book = book
        self.event = event.copy()
        self.event.flags.writeable = False

    def _close(self, past: np.ndarray, current: np.ndarray) -> np.ndarray:
        """Compile the three prior indices and current point directly to one byte."""
        # This tensor is a same-tick operand of the old decoder, never a recurrent state.
        pair = np.empty((len(current), 2, self.event.shape[2]), dtype=self.event.dtype)
        np.subtract(self.event[0, past[:, 2]], self.event[0, past[:, 0]], out=pair[:, 0])
        np.subtract(self.event[1, current], self.event[1, past[:, 1]], out=pair[:, 1])
        return _pack(self.book.bits(pair))

    def encode(self, moves: np.ndarray, slots: tuple[int, ...], compact: bool = False) -> Frame:
        """Process [N,T] integer points in time order, T even and at least twelve.

        Dense gates implement the initial-frame signed phase recurrence. In
        compact mode, extras are stored in ascending slot order as uint8 codes.
        Slots excluded at write time return zeros regardless of later requests.
        """
        x = np.asarray(moves)
        if (x.ndim != 2 or not len(x) or x.shape[1] < 12 or x.shape[1] % 2
                or x.dtype.kind not in "iu"):
            raise ValueError("Expected nonempty integer histories of even length >= 12")
        if (not isinstance(slots, tuple) or not slots
                or not all(isinstance(k, Integral) and not isinstance(k, bool)
                           and 0 <= k <= 2 for k in slots)
                or 0 not in slots or len(set(slots)) != len(slots) or type(compact) is not bool):
            raise ValueError("Select distinct slots from (0,1,2), including 0, and a Boolean mode")
        n, width = len(x), self.event.shape[2]
        dense_slots = (0,) if compact else slots
        extras = tuple(sorted(set(slots) - set(dense_slots)))
        states = {j: np.zeros((n, 2, width), dtype=self.event.dtype) for j in dense_slots}
        codes = np.empty((n, len(extras)), dtype=np.uint8)
        past = np.empty((n, 3 if extras else 0), dtype=np.uint8)
        for t, point in enumerate(x.T):
            if point.min() < 0 or point.max() >= 100:
                raise ValueError("A point is outside the 10x10 board")
            block, local = divmod(t, 4)
            if block in states:
                # At multiples of four the inverse clock returns to the same phase.
                channel = t % 2
                part = states[block][:, channel]
                write = np.subtract if local < 2 else np.add
                write(part, self.event[channel, point], out=part)
            elif block in extras:
                if local < 3:
                    past[:, local] = point
                else:
                    codes[:, extras.index(block)] = self._close(past, point)
                    past.fill(0)
            # After the gates close, later observations cannot rewrite the state.

        bits = np.zeros((n, 3, 4), dtype=np.int64)
        for j, state in states.items():
            bits[:, j] = self.book.bits(state)
        for col, j in enumerate(extras):
            bits[:, j] = _unpack(codes[:, col])
        state_bytes = (sum(v.nbytes for v in states.values()) + codes.nbytes)//n
        # Shape-based conservative array budgets. Readout workspaces are reused
        # across blocks. Exclude interpreter, BLAS and allocator overhead.
        size = self.event.itemsize
        features, rules = (width+1)**2, len(self.book.base.rules)
        decode = 8*(features + width**2 + 6*width + 40)
        if extras:
            decode += 4*width*size  # two differences and two gathered event vectors
        shared = 8*(features*(rules+4) + 3*(rules+1)**2)
        return Frame(base=states[0], bits=bits, state_bytes=state_bytes,
                     peak_bytes=state_bytes+past.nbytes//n, dense=len(states), packed=codes,
                     decode_bytes=decode, decode_shared_bytes=shared,
                     output_bytes=bits.nbytes//n, write_bytes=width*size)
