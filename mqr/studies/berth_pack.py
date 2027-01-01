"""E37. Shared six-phase E36 writer with guarded retirement of complete blocks."""
from __future__ import annotations

from array import array
from hashlib import sha256
import json
import math

import numpy as np

from mqr.studies.cove_pack import BYTES, freeze, thaw
from mqr.studies.cove_shift import Changing
from mqr.studies.cove_student import (
    BASIS, COLUMNS, FORMS, MAX_ACTIVE, Q, SIGNS, WIDTH, Lesson, Student,
)

ROWS = MAX_ACTIVE
BLOCK = ROWS * COLUMNS * 8
TOL = 1.e-11
BOUNDARY = .5 + 5.e-11
SIGNATURE = b'berth/E36/1'
DEFAULT_VISITS = 8192


def _patterns(board: int) -> np.ndarray:
    """A superset of possible single-lag votes, for one sign of the board difference."""
    left = SIGNS[:, 0] * board
    rows = []
    for lag in (-1, 0, 1):
        right = SIGNS[:, 1] * lag
        if not lag or not board:
            rows.append(np.tile((left+right) > 0, (FORMS, 1)))
            continue
        # For each nonzero magnitude ratio, either the first or second operand
        # dominates, except that at most one interior form can have a tie.
        for j in range(1, FORMS):
            v = np.tile(right > 0, (FORMS, 1))
            v[:j] = left > 0
            rows.append(v)
            if j < FORMS-1:
                tie = v.copy()
                tie[j] = (left+right) > 0
                rows.append(tie)
    return np.asarray(rows).reshape(len(rows), -1)


PATTERNS = tuple(_patterns(c) for c in (-1, 0, 1))


def certified(w: np.ndarray, difference: float, visits: int = DEFAULT_VISITS) -> bool:
    """Prove no E36 legal two-point judgment can cross the rounded .5 boundary.

    The inputs must be the original E36 posterior [312] and the L1 change.
    Fail closed if the independent-lag relaxation or the work cap is too loose.
    """
    if (w.shape != (WIDTH,) or not 0 <= difference <= TOL or
            not np.linalg.norm(w, 1) <= 1.+1.e-10):
        return False
    scale = 10**13
    pad = math.ceil(difference*scale) + 20
    boundary = round(BOUNDARY*scale)
    for pattern in PATTERNS:
        parts = pattern @ w.reshape(FORMS*4, 6)
        scaled = np.rint(parts*scale).astype(np.int64)
        cols = [np.unique(part) for part in scaled.T]
        cols.sort(key=lambda v: v[-1]-v[0], reverse=True)
        # A single address often dominates. Skip the paired search in this case.
        lo = sum(row[0] for row in cols[1:])
        hi = sum(row[-1] for row in cols[1:])
        if not np.any((cols[0]+lo <= boundary+pad) & (cols[0]+hi >= boundary-pad)):
            if visits <= 0:
                return False
            continue
        # Necessary bounds for a pair to reach the threshold even at the
        # most favorable values of the other four addresses.
        pairs = []
        for j in (0, 2, 4):
            u, v = cols[j:j+2]
            vals = np.unique(u[:,None]+v)
            others = cols[:j]+cols[j+2:]
            minimum = boundary-pad-sum(x[-1] for x in others)
            maximum = boundary+pad-sum(x[0] for x in others)
            vals = vals[(vals >= minimum) & (vals <= maximum)]
            if not len(vals):
                break
            pairs.append(vals)
        if len(pairs) < 3:
            continue
        little, mid, large = sorted(pairs, key=len)
        for a in little:
            visits -= 1
            if visits < 0:
                return False
            i = mid.searchsorted(boundary-a-pad-large[-1])
            j = mid.searchsorted(boundary-a+pad-large[0], side='right')
            if i >= j:
                continue
            remain = boundary-a-mid[i:j]
            left = np.searchsorted(large, remain-pad)
            right = np.searchsorted(large, remain+pad, side='right')
            if np.any(left < right):
                return False
            del remain, left, right
        del little, mid, large, pairs, vals
    return True


class Counted(Lesson):
    """Count only paid disagreements. Overflow disables archival but not E36 learning."""

    def __init__(self, axis: int, lag: int, source: np.ndarray, active: bool):
        super().__init__(axis, lag, source, active)
        self.lag = lag
        self.count = np.zeros(WIDTH, np.uint8)

    def settle(self, label: bool | None) -> float:
        question = self.pending
        size = super().settle(label)
        if label is not None and self.n <= 32:
            self.count += question.ravel() != label
        return size

    def candidate(self) -> bytes | None:
        if not 1 <= self.n <= 32:
            return None
        return freeze(self.axis, self.lag, self.pi, self.count, self.n)


class Store:
    """One mutable physical ring, with immutable retired pages or frozen dense fallbacks."""

    def __init__(self, compress: bool, visits: int):
        self.compress = compress
        self.visits = visits
        self.pages = []
        self.hot = None
        self.shadow = []
        self.axes = []
        self.age = 0
        self.last = None

    @property
    def nbytes(self) -> int:
        """Includes in-flight shadow codes and one axis byte per shadow."""
        return (sum(len(p) if type(p) is bytes else p.nbytes for p in self.pages)
                + (0 if self.hot is None else self.hot.nbytes)
                + sum(len(b) for b in self.shadow if b is not None) + len(self.axes))

    def read(self, pos: int) -> np.ndarray:
        """Decode only one [325] row. Compression never requires reactivating the source."""
        if not 0 <= pos < len(self.pages)*ROWS + self.age:
            raise IndexError(pos)
        i, slot = divmod(pos, ROWS)
        if i == len(self.pages):
            return BASIS[self.age-1-slot] @ self.hot
        page = self.pages[i]
        if type(page) is bytes:
            return thaw(page[slot*BYTES:(slot+1)*BYTES])[1]
        return BASIS[ROWS-1-slot] @ page

    def check(self) -> str:
        """Each gate examines real values before committing any part of a page."""
        if not self.compress:
            return 'disabled'
        for j, (blob, axis) in enumerate(zip(self.shadow, self.axes, strict=True)):
            if blob is None:
                return 'overflow'
            try:
                channel, cold = thaw(blob)
            except (ValueError, TypeError, ArithmeticError):
                return 'format'
            if channel != axis:
                return 'address'
            old = BASIS[ROWS-1-j] @ self.hot
            delta = np.linalg.norm(cold[:WIDTH]-old[:WIDTH], 1)
            if not (delta <= TOL and np.max(np.abs(cold[WIDTH:]-old[WIDTH:])) <= TOL):
                return 'posterior'
            if not np.array_equal(np.round(cold[WIDTH:], 9), np.round(old[WIDTH:], 9)):
                return 'transfer'
            if not certified(old[:WIDTH], delta, self.visits):
                return 'boundary'
        return 'retired'

    def put(self, lesson: Counted) -> int:
        if lesson.n <= 0 or lesson.pending is not None:
            raise ValueError('Require a completed, paid lesson')
        packet = lesson.packet()
        if not np.isfinite(packet).all():
            raise ValueError('Nonfinite posterior')
        slot = len(self.pages)*ROWS + self.age
        blob = lesson.candidate() if self.compress else None
        if self.hot is None:
            self.hot = np.zeros((ROWS, COLUMNS))
        else:
            self.hot = Q @ self.hot
        for i, s in enumerate(BASIS[0]):
            if s:
                self.hot[i] += s*packet
        if self.compress:
            self.shadow.append(blob)
            self.axes.append(lesson.axis)
        self.last = None
        self.age += 1
        if self.age == ROWS:
            self.last = self.check()
            page = b''.join(self.shadow) if self.last == 'retired' else self.hot
            self.pages.append(page)
            self.hot = None
            self.age = 0
            self.shadow.clear()
            self.axes.clear()
        return slot


class Route:
    """A logical E36 lane, pointing into shared storage in chronological order."""

    def __init__(self, cache: Store):
        self.cache = cache
        self.slots = array('I')
        self.gain = 0.

    @property
    def n(self) -> int:
        return len(self.slots)

    def read(self, j: int) -> np.ndarray:
        if not 0 <= j < self.n:
            raise IndexError(j)
        return self.cache.read(self.slots[j])

    def scores(self) -> np.ndarray:
        return sum((np.round(self.read(j)[WIDTH:], 9) for j in range(self.n)), np.zeros(FORMS))


class _Storage:
    """Adapt E36 admission and question selection without changing their implementations."""

    @property
    def nbytes(self) -> int:
        return self.cache.nbytes + sum(8 + len(r.slots)*r.slots.itemsize for r in self.lanes.values())

    def begin(self, key: tuple, axis: int, lag: int) -> Counted:
        if any(type(v) not in (int, np.int32, np.int64) or not 0 <= v < 6 for v in (axis, lag)):
            raise ValueError('Expected two integer channels')
        if not isinstance(key, tuple) or not _valid_key(key):
            raise ValueError('Use a tuple of text or integer identifiers')
        old = super().begin(key, int(axis), int(lag))
        current = Counted(int(axis), int(lag), old.source, old.active)
        self.current = (key, self.current[1], current)
        return current

    def seal(self) -> None:
        if self.current is None:
            raise ValueError('No lesson')
        key, route, lesson = self.current
        if lesson.pending is not None:
            raise ValueError('Unsettled verdict')
        if lesson.n:
            if len(self.index) >= 2**(8*array('I').itemsize):
                raise OverflowError('Address exhausted')
            gain = lesson.score()
            pos = self.cache.put(lesson)
            lane = self.lanes.setdefault(route, Route(self.cache))
            self.index[key] = (route, lane.n, lesson.axis)
            lane.slots.append(pos)
            lane.gain += gain
        self.current = None

    def checkpoint(self) -> bytes:
        """Save a sealed student including a partial hot page. No pickle or teacher data."""
        if self.current is not None:
            raise ValueError('Only checkpoint a sealed student')
        c = self.cache
        meta = dict(mode='audit' if isinstance(self, Changing) else self.mode,
                    compress=c.compress, visits=c.visits, gain=[(r,l.gain) for r,l in self.lanes.items()],
                    keys=list(self.index.items()), page_types=[type(p) is bytes for p in c.pages],
                    shadow=[b is not None for b in c.shadow], axes=c.axes, age=c.age)
        header = json.dumps(meta, allow_nan=False, separators=(',', ':')).encode()
        payload = [SIGNATURE, len(header).to_bytes(8, 'little'), header]
        for p in c.pages:
            payload.append(p if type(p) is bytes else p.astype('<f8', copy=False).tobytes())
        if c.hot is not None:
            payload.append(c.hot.astype('<f8', copy=False).tobytes())
            payload.extend(b for b in c.shadow if b is not None)
        content = b''.join(payload)
        return sha256(content).digest() + content


class Packed(_Storage, Student):
    """Shared physical storage with the E36A bank, pool or fresh policy."""

    def __init__(self, mode: str = 'bank', *, compress: bool = True, visits: int = DEFAULT_VISITS):
        super().__init__(mode)
        self.cache = Store(compress, visits)


class Audited(_Storage, Changing):
    """Shared physical storage with the E36C change-detection policy."""

    def __init__(self, *, compress: bool = True, visits: int = DEFAULT_VISITS):
        super().__init__(True)
        self.cache = Store(compress, visits)


def _valid_key(v) -> bool:
    return type(v) in (str, int) or (type(v) is tuple and all(_valid_key(z) for z in v))


def _as_tuple(v):
    return tuple(_as_tuple(x) for x in v) if type(v) is list else v


def restore(blob: bytes) -> Packed | Audited:
    """Restore this version's own intact checkpoints to independent student objects."""
    content = blob[32:]
    if blob[:32] != sha256(content).digest() or not content.startswith(SIGNATURE):
        raise ValueError('Invalid checkpoint or version')
    pos = len(SIGNATURE)

    def read(n: int) -> bytes:
        nonlocal pos
        if n < 0 or len(content)-pos < n:
            raise ValueError('Checkpoint length')
        pos += n
        return content[pos-n:pos]

    def matrix() -> np.ndarray:
        a = np.frombuffer(read(BLOCK), '<f8').reshape(ROWS, COLUMNS).astype(float, copy=True)
        if not np.isfinite(a).all():
            raise ValueError('Invalid matrix')
        return a

    data = json.loads(read(int.from_bytes(read(8), 'little')))
    args = dict(compress=data['compress'], visits=data['visits'])
    model = Audited(**args) if data['mode'] == 'audit' else Packed(data['mode'], **args)
    c = model.cache
    for r,g in data['gain']:
        if r in model.lanes or not 0 <= r < 6 or not math.isfinite(g):
            raise ValueError('Invalid route')
        model.lanes[r] = Route(c)
        model.lanes[r].gain = g
    c.age = data['age']
    if not 0 <= c.age < ROWS or len(data['keys']) != ROWS*len(data['page_types'])+c.age:
        raise ValueError('Invalid count')
    for p, (name, (r, j, a)) in enumerate(data['keys']):
        key = _as_tuple(name)
        if (type(key) is not tuple or not _valid_key(key) or key in model.index or
                r not in model.lanes or model.lanes[r].n != j or not 0 <= a < 6 or
                r != (0 if model.mode == 'pool' else a)):
            raise ValueError('Invalid address')
        model.index[key] = (r, j, a)
        model.lanes[r].slots.append(p)
    for kind in data['page_types']:
        c.pages.append(read(BYTES*ROWS) if kind else matrix())
    if c.age:
        c.hot = matrix()
    c.axes = data['axes']
    c.shadow = [read(BYTES) if present else None for present in data['shadow']]
    if len(c.axes) != len(c.shadow) or len(c.axes) != (c.age if c.compress else 0) or pos != len(content):
        raise ValueError('Invalid shadow or trailing bytes')
    for p, (_, _, a) in enumerate(model.index.values()):
        i, j = divmod(p, ROWS)
        if i < len(c.pages):
            page = c.pages[i]
            if type(page) is bytes and thaw(page[BYTES*j:BYTES*(j+1)])[0] != a:
                raise ValueError('Wrong archived axis')
        elif c.compress and (c.axes[j] != a or
                            (c.shadow[j] is not None and thaw(c.shadow[j])[0] != a)):
            raise ValueError('Wrong pending axis')
    return model
