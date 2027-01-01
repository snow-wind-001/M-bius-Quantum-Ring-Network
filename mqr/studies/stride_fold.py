"""E11 runtime state folding. Keep E10 A and one byte per admitted B/C/D/E block."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from mqr.studies.orbit_state import Encoder as OrbitEncoder, Frame as OrbitFrame, _unpack
from mqr.studies.stride_state import Encoder, Frame
from mqr.studies.stride_student import products

if TYPE_CHECKING:
    from mqr.studies.stride_coach import Coach

ALL = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class FoldedFrame(Frame):
    """Same API as Frame. Additional packed D/E columns follow sorted enabled slots."""
    extra: np.ndarray


class FoldStream:
    """Consume [N] point indices per tick. Only A, byte codes and three pending points persist."""

    def __init__(self, old: OrbitEncoder, n: int, slots: tuple[int, ...] = ALL):
        if (not isinstance(n, Integral) or isinstance(n, bool) or n <= 0
                or not isinstance(slots, tuple) or not {0, 1, 2}.issubset(slots)
                or len(set(slots)) != len(slots) or not all(
                    isinstance(s, Integral) and not isinstance(s, bool) and s in ALL for s in slots)):
            raise ValueError('Expected a positive row count and distinct slots including A/B/C')
        self._old = old
        self._slots = tuple(sorted(slots))[1:]
        event = old.event
        self._base = np.zeros((n, 2, event.shape[2]), dtype=event.dtype)
        self._codes = np.zeros((n, len(self._slots)), dtype=np.uint8)
        self._past = np.zeros((n, 3), dtype=np.uint8)
        self._step = 0
        self._done = False

    @property
    def resident_bytes(self) -> int:
        """Persistent numeric array bytes per row, excluding model, controller and outputs."""
        pending = 0 if self._past is None else self._past.nbytes
        return (self._base.nbytes+self._codes.nbytes+pending)//len(self._base)

    def _close(self, block: int, points: np.ndarray) -> np.ndarray:
        return self._old._close(self._past, points)

    def push(self, points: np.ndarray) -> None:
        """Consume one move for every stream without retaining the input array."""
        x = np.asarray(points)
        if self._done:
            raise RuntimeError('This stream has ended')
        if (x.shape != (len(self._base),) or x.dtype.kind not in 'iu'
                or x.min() < 0 or x.max() >= 100):
            raise ValueError('Expected one integer board point per stream')
        block, local = divmod(self._step, 4)
        if block == 0:
            part = self._base[:, local % 2]
            op = np.subtract if local < 2 else np.add
            op(part, self._old.event[local % 2, x], out=part)
        elif block in self._slots:
            if local < 3:
                self._past[:, local] = x
            else:
                self._codes[:, self._slots.index(block)] = self._close(block, x)
                self._past.fill(0)
                if block == self._slots[-1]:
                    self._past = None
        self._step += 1

    def finish(self) -> FoldedFrame:
        """Decode only at the question boundary. Unwritten slots remain all zeros."""
        if self._done or self._step < 20 or self._step % 2 or self._past is not None:
            raise RuntimeError('Need a new completed, even history of at least 20 moves')
        n, _, width = self._base.shape
        bits = np.zeros((n, 5, 4), dtype=np.int64)
        bits[:, 0] = self._old.book.bits(self._base)
        for j, slot in enumerate(self._slots):
            bits[:, slot] = _unpack(self._codes[:, j])
        # Keep E10 output arrays and their existing workspace accounting separate.
        old_bits = bits[:, :3].copy()
        size = self._base.itemsize
        features, rules = (width+1)**2, len(self._old.book.base.rules)
        decode = 8*(features+width**2+6*width+40)+4*width*size
        shared = 8*(features*(rules+4)+3*(rules+1)**2)
        original = 2*width*size+2
        old = OrbitFrame(self._base, old_bits, original, original+3, 1, self._codes[:, :2],
                         decode, shared, old_bits.nbytes//n, width*size)
        self._done = True
        return FoldedFrame(old, bits, self.resident_bytes, self.resident_bytes+3,
                           1, self._codes[:, 2:])


def compare(before: Frame, after: FoldedFrame) -> dict:
    """Exact per-row checks of A, B/C, D/E, and all 160 unsigned product columns."""
    if before.bits.shape != after.bits.shape or before.bits.shape[1:] != (5, 4):
        raise ValueError('Mismatched deployment frames')
    old = ((before.base != after.base).any((1, 2))
           | (before.old.packed != after.old.packed).any(1)
           | (before.old.bits != after.old.bits).any((1, 2))
           | (before.bits[:, :3] != after.bits[:, :3]).any((1, 2)))
    diff = before.bits[:, 3:] != after.bits[:, 3:]
    delta = products(before.bits) != products(after.bits)
    bad = old | diff.any((1, 2)) | delta.any(1)
    return dict(rows=len(bad), changed=int(bad.sum()), old_rows=int(old.sum()),
                extra_signs=int(diff.sum()), products=int(delta.sum()))


class GuardedEncoder(Encoder):
    """Default to dense D/E. Switch only after two disjoint, unlabelled checks pass."""

    _folded = False
    _stream_type = FoldStream

    @property
    def folded(self) -> bool:
        return self._folded

    def disable(self) -> None:
        self._folded = False

    def stream(self, n: int, slots: tuple[int, ...] = ALL) -> FoldStream:
        """Return a verified one-tick interface for a new observation."""
        if not self.folded:
            raise RuntimeError('Verify folding against the current parent first')
        return self._stream_type(self.old, n, slots)

    def _compact(self, moves: np.ndarray, slots: tuple[int, ...]) -> FoldedFrame:
        x = np.asarray(moves)
        if x.ndim != 2 or not len(x) or x.shape[1] < 20 or x.shape[1] % 2:
            raise ValueError('Need a nonempty set of even histories with at least 20 moves')
        stream = self._stream_type(self.old, len(x), slots)
        for step in x.T:
            stream.push(step)
        return stream.finish()

    def encode(self, moves: np.ndarray, slots: tuple[int, ...] = ALL) -> Frame:
        if not self.folded:
            return super().encode(moves, slots)
        return self._compact(moves, slots)

    def verify(self, witnesses: list[np.ndarray], checks: list[np.ndarray]) -> dict:
        """Require distinct first-twenty-stone layouts and lower persistent and peak costs.

        A malformed check raises with dense mode restored. Neither panel nor digests
        are retained by this encoder. No known prompts, labels or student updates enter.
        """
        self.disable()
        if not witnesses or not checks:
            raise ValueError('Need two independent, nonempty collections of histories')
        seen = set()
        groups = []
        for panel in (witnesses, checks):
            totals = dict(rows=0, changed=0, old_rows=0, extra_signs=0, products=0)
            for batch in panel:
                before = super().encode(batch, ALL)
                x = np.asarray(batch)
                layouts = {sha256(row.tobytes()).digest() for row in
                           np.sort(x[:, :20].astype(np.uint8), axis=1)}
                if layouts & seen:
                    raise ValueError('Repeated initial layout across verification batches')
                seen.update(layouts)
                after = self._compact(x, ALL)
                if before.dense != 3 or after.dense != 1 or after.extra.shape != (len(x), 2):
                    raise ArithmeticError('Unexpected D/E storage mode')
                stats = compare(before, after)
                for k, v in stats.items():
                    totals[k] += v
                if (after.state_bytes >= before.state_bytes or after.peak_bytes >= before.peak_bytes):
                    raise ArithmeticError('No state memory reduction')
            groups.append(totals)
        changed = sum(g['changed'] for g in groups)
        self._folded = changed == 0
        return dict(folded=self.folded, changed=changed, rows=sum(g['rows'] for g in groups),
                    before=before.state_bytes, after=after.state_bytes, peak=after.peak_bytes,
                    prior_peak=before.peak_bytes, witness=groups[0], check=groups[1])


def install(coach: Coach, witnesses: list[np.ndarray], checks: list[np.ndarray]) -> dict:
    """Optional per-process switch for a settled Coach. A fresh process must reverify."""
    if coach.window is not None or coach.pending is not None:
        raise RuntimeError('Settle the current observation before changing the encoder')
    if isinstance(coach.encoder, GuardedEncoder):
        coach.encoder.disable()
    candidate = GuardedEncoder(coach.student.parent, coach.encoder.event)
    report = candidate.verify(witnesses, checks)
    if report['folded']:
        coach.encoder = candidate
    return report
