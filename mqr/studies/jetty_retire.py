"""Distil the four E14 board atoms and twelve registered signed follow-ups at rest."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from mqr.studies.bridge_student import unit

PAST, NOW = np.where(~np.eye(100, dtype=bool))
TOL = 1.e-10


@dataclass(frozen=True)
class Actions:
    atoms: np.ndarray   # signed [N,5,4]
    follow: np.ndarray  # signed [N,12]


def _check_points(color: int, x: np.ndarray, y: np.ndarray) -> None:
    if (color not in (0, 1) or x.shape != y.shape or x.ndim != 1 or not len(x)
            or x.dtype.kind not in 'iu' or y.dtype.kind not in 'iu'
            or min(x.min(), y.min()) < 0 or max(x.max(), y.max()) >= 100 or (x == y).any()):
        raise ValueError('Two distinct points of one color required')


class _Decoder:
    def predict(self, moves: np.ndarray) -> Actions:
        """Integer [N,T], T even and >=20. Consume the stream one tick at a time."""
        if moves.ndim != 2:
            raise ValueError('Need a matrix')
        stream = Stream(self, len(moves))
        for row in moves.T:
            stream.push(row)
        return stream.finish()


@dataclass(frozen=True)
class Student(_Decoder):
    """Independent payload. No source weights, original states or board teacher required."""

    ranks: bytes        # [4,100] learned ordinal positions
    axes: bytes         # [4] chosen color for each atom
    owners: bytes       # [16] projection to four atoms before corrections
    exceptions: bytes   # sorted packed uint16 address plus uint16 XOR mask

    @property
    def size(self) -> int:
        return sum(map(len, (self.ranks, self.axes, self.owners, self.exceptions)))

    def lookup(self, color: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """One word per distinct ordered pair [N] of board points for one color."""
        x, y = np.asarray(x), np.asarray(y)
        _check_points(color, x, y)
        rank = np.frombuffer(self.ranks, 'u1').reshape(4, 100)
        axes = np.frombuffer(self.axes, 'u1').reshape(4)
        owner = np.frombuffer(self.owners, 'u1').reshape(16)
        pred = (rank[:, y] > rank[:, x]) & (axes[:, None] == color)
        base = np.sum(pred[owner] << np.arange(16, dtype=np.uint16)[:, None],
                      axis=0, dtype=np.uint16)
        rows = np.frombuffer(self.exceptions, '<u2').reshape(-1, 2)
        if len(rows):
            key = 10000*color+100*x.astype(np.uint16)+y.astype(np.uint16)
            ix = np.minimum(np.searchsorted(rows[:, 0], key), len(rows)-1)
            base ^= np.where(rows[ix, 0] == key, rows[ix, 1], np.uint16(0))
        return base


@dataclass(frozen=True)
class Linear(_Decoder):
    """Same certificate, but keep a shared embedding and one linear projection per atom."""

    event: bytes
    columns: bytes
    axes: bytes
    owners: bytes
    bias: bytes

    @property
    def size(self) -> int:
        return sum(map(len, vars(self).values()))

    def lookup(self, color: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        _check_points(color, x, y)
        event = np.frombuffer(self.event, '<f8').reshape(2, 100, -1)
        w = np.frombuffer(self.columns, '<f8').reshape(4, -1)
        axes = np.frombuffer(self.axes, 'u1').reshape(4)
        owner = np.frombuffer(self.owners, 'u1').reshape(16)
        bias = np.frombuffer(self.bias, '<f8').reshape(16)
        diff = unit(event[color, y]-event[color, x])
        logit = (diff @ w.T)[:, owner]+bias
        votes = ((logit >= 0) & (axes[owner] == color)).astype(np.uint16)
        return np.sum(votes << np.arange(16, dtype=np.uint16), axis=1, dtype=np.uint16)


class Stream:
    """Four bytes per history plus two scratch points until hand twenty."""

    def __init__(self, student: Student | Linear, n: int):
        if type(n) is not int or n < 1:
            raise ValueError('Empty stream')
        self.student = student
        self.data = np.zeros(n, dtype=np.uint32)
        self.pending = np.zeros((2, n), dtype=np.uint8)
        self.tick = 0

    def push(self, points: np.ndarray) -> None:
        if (self.tick < 0 or points.shape != self.data.shape or points.dtype.kind not in 'iu'
                or points.min() < 0 or points.max() >= 100):
            raise ValueError('Invalid event or already closed')
        block, t = divmod(self.tick, 4)
        if block < 5:
            color = t % 2
            if t < 2:
                self.pending[color] = points
            else:
                word = self.student.lookup(color, self.pending[color], points).astype(np.uint32)
                self.data |= (word & 15) << (4*block)
                if block == 0:
                    self.data |= (word >> 4) << 20
        self.tick += 1
        if self.tick == 20:
            self.pending = None

    def finish(self) -> Actions:
        if self.tick < 20 or self.tick % 2:
            raise RuntimeError('Expected a complete, even history')
        self.tick = -1
        bit = (self.data[:, None] >> np.arange(32, dtype=np.uint32)) & 1
        signs = 2*bit.astype(np.int8)-1
        return Actions(signs[:, :20].reshape(-1, 5, 4), signs[:, 20:])


@dataclass(frozen=True)
class Projection:
    """Private compilation targets. No row contains a task truth label."""

    axes: np.ndarray
    owners: np.ndarray
    scores: np.ndarray
    residual: np.ndarray
    primary: np.ndarray

    def word(self, color: int) -> np.ndarray:
        active = (self.axes[self.owners] == color)[:, None]
        return np.sum(((self.scores >= 0) & active) << np.arange(16, dtype=np.uint16)[:, None],
                      axis=0, dtype=np.uint16)


def project(event: np.ndarray, weights: np.ndarray, follow: list[tuple[int, float]]) -> Projection:
    """Use only [2,100,D] frozen embeddings and [1+2D+D²,4] learned atom columns."""
    if (event.ndim != 3 or event.shape[:2] != (2, 100) or event.shape[2] == 0
            or weights.shape != ((event.shape[2]+1)**2, 4)
            or event.dtype != np.float64 or weights.dtype != np.float64
            or not np.isfinite(event).all() or not np.isfinite(weights).all()
            or len(follow) != 12 or any(i not in range(4) or not np.isfinite(b) for i,b in follow)):
        raise ValueError('Invalid source or unregistered follow-up')
    d = event.shape[2]
    linear = weights[1:1+2*d].reshape(2, d, 4)
    norm = np.linalg.norm(linear, axis=1)
    axes = norm.argmax(0)
    owner = np.array(list(range(4))+[i for i, _ in follow], dtype=np.uint8)
    bias = np.array([0.]*4+[b for _, b in follow])
    delta = unit(event[:, NOW]-event[:, PAST])
    projected = (delta @ linear)[axes, :, np.arange(4)]
    scores = (weights[0, :, None]+projected)[owner]+bias[:, None]
    # The other normalized color has norm <= 1. The tensor product does too.
    omitted = norm.min(0)+np.linalg.norm(weights[1+2*d:], axis=0)
    if not np.isfinite(scores).all() or not np.isfinite(omitted).all():
        raise ArithmeticError('Invalid projection')
    return Projection(axes.astype(np.uint8), owner, scores, omitted[owner], projected)


def distil(p: Projection) -> Student:
    """Learn ordinal scores by win counts, then repair each action on the finite dictionary."""
    rank = np.stack([np.bincount(NOW[row > 0], minlength=100) for row in p.primary])
    simple = Student(rank.astype('u1').tobytes(), p.axes.tobytes(), p.owners.tobytes(), b'')
    patches = []
    for c in (0, 1):
        delta = simple.lookup(c, PAST, NOW) ^ p.word(c)
        use = np.flatnonzero(delta)
        patches.append(np.column_stack((10000*c+100*PAST[use]+NOW[use], delta[use])))
    return Student(simple.ranks, simple.axes, simple.owners, np.vstack(patches).astype('<u2').tobytes())


def linear(p: Projection, event: bytes, weights: np.ndarray, follow: list[tuple[int, float]]) -> Linear:
    """Build a light direct decoder, sharing immutable little-endian FP64 events."""
    d = len(event)//1600
    bias = weights[0, p.owners]+np.array([0.]*4+[b for _, b in follow])
    w = weights[1:1+2*d].reshape(2, d, 4)[p.axes, :, np.arange(4)]
    return Linear(event, w.astype('<f8').tobytes(), p.axes.tobytes(),
                  p.owners.tobytes(), bias.astype('<f8').tobytes())


def certify(p: Projection, student: Student | Linear) -> dict:
    """Sufficient bound in exact arithmetic. Mandatory empirical cross-checks follow."""
    if type(student) not in (Student, Linear) or any(type(b) is not bytes for b in vars(student).values()):
        raise ValueError('Need an immutable standalone student')
    gap = np.abs(p.scores).min(1)-p.residual
    errors = sum(int(np.count_nonzero(student.lookup(c, PAST, NOW) ^ p.word(c))) for c in (0, 1))
    return dict(gap=float(gap.min()), insufficient=int((gap <= TOL).sum()),
                pairs_changed=errors, passed=bool(not errors and (gap > TOL).all()))


def gate(p: Projection, student: Student | Linear, teacher: Callable[[np.ndarray], Actions],
         panels: tuple[list[np.ndarray], list[np.ndarray]],
         source_bytes: int) -> tuple[Student | Linear | None, dict]:
    """Return no replacement on a failed certificate, changed decision or no storage saving."""
    report = certify(p, student)
    if len(panels) != 2 or not all(panels):
        raise ValueError('Need two independent panels')
    seen, stats = set(), []
    for group in panels:
        rows = atoms = follow = 0
        for x in group:
            guess = student.predict(x)
            layouts = {bytes(row) for row in np.sort(x[:, :20].astype('u1'), axis=1)}
            if layouts & seen:
                raise ValueError('Repeated layout')
            seen.update(layouts)
            ref = teacher(x)
            if ref.atoms.shape != guess.atoms.shape or ref.follow.shape != guess.follow.shape:
                raise ValueError('Incompatible answer contract')
            rows += len(x)
            atoms += int(np.count_nonzero(ref.atoms != guess.atoms))
            follow += int(np.count_nonzero(ref.follow != guess.follow))
        stats.append(dict(rows=rows, atoms=atoms, follow=follow))
    ok = (report['passed'] and student.size < source_bytes
          and all(not r['atoms'] and not r['follow'] for r in stats))
    return student if ok else None, dict(**report, panels=stats, retire=ok)

