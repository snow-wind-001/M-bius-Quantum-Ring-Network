"""E24. In-place event writes, causal address selection and protected readout learning."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
from math import log

import numpy as np

from mqr.studies.estuary_scale import Decision, signed

MODES = ('ring4', 'slots4', 'shear4', 'fade4', 'packed5', 'fifo7',
         'ring3', 'packed8', 'fifo32', 'evict4')
LIMIT = 64


def rotate(a: int, b: int, phase: int) -> tuple[int, int]:
    """A signed Givens rotation, exact on the byte range occupied here."""
    p = phase & 3
    if not p:
        return a, b
    if p == 1:
        return -b, a
    if p == 2:
        return -a, -b
    return b, -a


def mix(p: int, q: int) -> tuple[int, int]:
    """Orthogonal Hadamard on the centered pair followed by fixed sqrt(2) scaling."""
    return p+q-99, p-q


def unmix(u: int, v: int) -> tuple[int, int]:
    return (u+v+99)//2, (u-v+99)//2


def _signed(n: int) -> int:
    return n-256 if n > 127 else n


def _shrink(n: int) -> int:
    return (1 if n >= 0 else -1)*(96*abs(n)//100)


class Bank:
    """Only data survives between moves. Tag 8 means unmarked. No clock or raw replay."""
    __slots__ = ('kind', 'capacity', 'data')

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError('Unknown representation')
        self.kind = 'ring' if mode == 'evict4' else mode.rstrip('0123456789')
        self.capacity = int(mode[len(mode.rstrip('0123456789')):])
        self.data = bytearray()
        self.begin(0)

    def begin(self, mask: int) -> None:
        if not 0 <= mask <= 255 or mask.bit_count() > self.capacity:
            raise ValueError('Quota exceeded')
        n = mask.bit_count()
        if self.kind == 'fifo':
            self.data = bytearray((11*self.capacity+7)//8)
            return
        if self.kind == 'packed':
            size = 1+(14*n+7)//8
        else:
            size = 1+int(self.kind in ('ring', 'fade'))+2*n
        self.data = bytearray(size)
        self.data[0] = mask

    def _offset(self, marker: int) -> int:
        pos = (self.data[0] & ((1 << marker)-1)).bit_count()
        return 1+int(self.kind in ('ring', 'fade'))+2*pos

    def _decode(self, marker: int) -> tuple[int, int]:
        i = self._offset(marker)
        x, y = _signed(self.data[i]), _signed(self.data[i+1])
        if self.kind in ('ring', 'fade'):
            x, y = rotate(x, y, -self.data[1])
            a, b = unmix(x, y)
            return max(0, min(99, a)), max(0, min(99, b))
        if self.kind == 'shear':
            return x, x+y
        return x-1, y-1

    def push(self, point: int, tag: int) -> None:
        """Marked channels receive exactly two events. Every stream ends after the second."""
        if not 0 <= point < 100 or not 0 <= tag <= 8:
            raise ValueError('Bad marked input')
        buf = self.data
        if self.kind == 'fifo':
            x = (int.from_bytes(buf, 'little') << 11) | (tag << 7) | point
            x &= (1 << (11*self.capacity))-1
            buf[:] = x.to_bytes(len(buf), 'little')
            return
        if buf[0] & (1 << tag):
            if self.kind == 'packed':
                shift = 8+14*((buf[0] & ((1 << tag)-1)).bit_count())
                x = int.from_bytes(buf, 'little')
                shift += 7*bool((x >> shift) & 127)
                buf[:] = (x | ((point+1) << shift)).to_bytes(len(buf), 'little')
            else:
                i = self._offset(tag)
                x, y = _signed(buf[i]), _signed(buf[i+1])
                if self.kind in ('ring', 'fade'):
                    x, y = rotate(x, y, -buf[1])
                    x, y = mix(x-1, point) if x else (point+1, 0)
                    x, y = rotate(x, y, buf[1])
                elif not x:
                    x, y = point+1, 0
                elif self.kind == 'shear':
                    x, y = x-1, point-(x-1)
                else:
                    y = point+1
                buf[i], buf[i+1] = x & 255, y & 255
        if self.kind in ('ring', 'fade'):
            forward = point % 2 == 0
            buf[1] = (buf[1] + (1 if forward else -1)) & 3
            for i in range(2, len(buf), 2):
                a, b = buf[i], buf[i+1]
                a, b = ((-b) & 255, a) if forward else (b, (-a) & 255)
                if self.kind == 'fade':
                    a, b = _shrink(_signed(a)) & 255, _shrink(_signed(b)) & 255
                buf[i], buf[i+1] = a, b

    def read(self) -> dict[int, tuple[int, int]]:
        """Decode at the terminal menu only. No coordinates kept outside the byte buffer."""
        buf = self.data
        if self.kind == 'fifo':
            x = int.from_bytes(buf, 'little')
            found = {}
            for _ in range(self.capacity):
                tag, point = (x >> 7) & 15, x & 127
                if tag < 8:
                    found.setdefault(tag, []).append(point)
                x >>= 11
            return {k: (v[1], v[0]) for k, v in found.items() if len(v) == 2}
        selected = [i for i in range(8) if (buf[0] >> i) & 1]
        if self.kind == 'packed':
            x = int.from_bytes(buf, 'little') >> 8
            return {k: (((x >> (14*j)) & 127)-1, ((x >> (14*j+7)) & 127)-1)
                    for j, k in enumerate(selected)}
        return {i: self._decode(i) for i in selected}


def _programs() -> tuple:
    # Entries are (control, left branch, right branch, invert selector, invert output).
    atoms = [(j, j, j, 0, s) for j in range(16) for s in range(2)]
    gates = []
    for c in range(8):
        for a, b in combinations([j for j in range(8) if j != c], 2):
            for i, j, k, u, v in product(range(2), repeat=5):
                gates.append((2*c+i, 2*a+j, 2*b+k, u, v))
    return tuple(atoms+gates)


PROGRAMS = _programs()
COUNT = len(PROGRAMS)
C, A, B, U, V = np.array(PROGRAMS, dtype=np.uint8).T
REQUIRES = np.array([(1 << (c//2)) | (1 << (a//2)) | (1 << (b//2))
                     for c, a, b, _, _ in PROGRAMS], np.uint8)
LOG_PRIOR = np.log(np.where(np.arange(COUNT) < 32, .4/32, .6/(COUNT-32)))
for shared in (C, A, B, U, V, REQUIRES, LOG_PRIOR):
    shared.setflags(write=False)


def action(code: int, bits: np.ndarray) -> int:
    c, a, b, u, v = PROGRAMS[code]
    return int(bits[b if bits[c] ^ u else a]) ^ v


def answers(ids: np.ndarray, bits: np.ndarray) -> np.ndarray:
    branch = np.where(bits[C[ids]] ^ U[ids], B[ids], A[ids])
    return bits[branch] ^ V[ids]


class Race:
    """Prequential scores only, including candidates not yet observable."""
    def __init__(self) -> None:
        self.score = LOG_PRIOR.copy()
        self.gain = np.zeros(COUNT, np.int16)
        self.paid = 0

    def update(self, ids: np.ndarray, votes: np.ndarray, y: int) -> tuple[int, bool]:
        self.paid += 1
        correct = (votes == y).astype(np.int16)
        self.score[ids] += np.where(correct, log(1.88), log(.12))
        self.gain[ids] += correct-int(y == 0)
        i = int(self.score.argmax())
        if self.score[i] < log(128.) or self.gain[i] < 2 or i not in ids:
            return i, False
        alternative = max(self.score[:i].max(initial=-np.inf), self.score[i+1:].max(initial=-np.inf))
        return i, bool(self.score[i]-alternative >= log(4.))

    def ordering(self) -> list[int]:
        # A tag can earn further observation time from its four elementary single-marker rules.
        scores = self.score[:32].reshape(8, 4).max(1)
        return sorted(range(8), key=lambda i: (-scores[i], i))


@dataclass(frozen=True)
class Outcome:
    key: str
    code: int | None
    paid: int
    operation: str
    score: float
    gain: int


class Student:
    """No query identity until act(). Both persistent and trial tags share the same bank."""
    def __init__(self, mode: str):
        self.bank = Bank(mode)
        self.mode = mode
        self.routes = {}
        self.order = []
        self.trial = self.key = self.pending = None
        self.running = False
        self.cost = Counter()

    def kept(self) -> int:
        return sum(1 << j for j in self.order)

    def layout(self) -> int:
        if self.bank.kind == 'fifo':
            return 0
        capacity = self.bank.capacity
        if self.trial is None:
            return self.kept()
        # Protected schemes never take a slot from an old behavior.
        tags = self.order[:capacity-1] if self.mode == 'evict4' else self.order.copy()
        for tag in self.trial.ordering():
            if len(tags) == capacity:
                break
            if tag not in tags:
                tags.append(tag)
        return sum(1 << j for j in tags)

    def start(self) -> None:
        if self.running or self.pending is not None:
            raise ValueError('Unresolved game')
        mask = self.layout()
        self.bank.begin(mask)
        c = self.cost
        c['games'] += 1
        c['shadow'] += (mask & ~self.kept()).bit_count()
        c['resident'] += (mask & self.kept()).bit_count()
        c['state'] += len(self.bank.data)
        c['peak'] = max(c['peak'], len(self.bank.data))
        c['displaced'] += (self.kept() & ~mask).bit_count()
        self.running = True

    def observe(self, point: int, tag: int) -> None:
        if not self.running or self.pending is not None:
            raise ValueError('No live history')
        self.bank.push(point, tag)

    def contest(self) -> Race:
        return Race()

    def act(self, key: str, pair: tuple[int, int]) -> Decision:
        if not self.running or self.pending is not None or not key:
            raise ValueError('Invalid decision')
        if self.key is not None and key != self.key:
            raise ValueError('Cannot interrupt an unpaid trial')
        values = self.bank.read()
        bits = np.zeros(16, np.uint8)
        mask = 0
        for tag, (a, b) in values.items():
            bits[2*tag], bits[2*tag+1] = signed(a, pair), signed(b, pair)
            mask |= 1 << tag
        code = self.routes.get(key)
        cold = code is not None and bool(int(REQUIRES[code]) & ~mask)
        buy = key not in self.routes
        choice = 0 if code is None or cold else action(code, bits)
        ids = votes = None
        if buy:
            if self.trial is None:
                self.trial, self.key = self.contest(), key
            ids = np.flatnonzero((REQUIRES & (255-mask)) == 0).astype(np.uint16)
            votes = answers(ids, bits)
            self.cost['ballots'] += len(ids)
            self.cost['solver'] += self.trial.score.nbytes + self.trial.gain.nbytes
            self.cost['ballot_bytes'] += ids.nbytes + votes.nbytes
        self.cost['cold'] += int(cold)
        d = Decision(choice, buy, cold)
        self.pending = d, ids, votes, key
        return d

    def _activate(self, code: int) -> None:
        needed = [k for k in range(8) if (int(REQUIRES[code]) >> k) & 1]
        added = set(needed).difference(self.order)
        tags = needed + [k for k in self.order if k not in needed]
        if len(tags) > self.bank.capacity and self.mode != 'evict4':
            raise ArithmeticError('Attempted to evict protected behavior')
        self.cost['activations'] += len(added)
        self.cost['dropped'] += max(0, len(tags)-self.bank.capacity)
        self.order = tags[:self.bank.capacity]

    def settle(self, correct: bool | None) -> Outcome | None:
        if self.pending is None:
            raise ValueError('Missing commitment')
        d, ids, votes, key = self.pending
        if (d.buy and type(correct) is not bool) or (not d.buy and correct is not None):
            raise ValueError('Receipt mismatch')
        self.pending, self.running = None, False
        if not d.buy:
            if d.cold:
                self.cost['wakes'] += 1
            if self.routes[key] is not None:
                self._activate(self.routes[key])
            return None
        self.cost['paid'] += 1
        t = self.trial
        k, ok = t.update(ids, votes, int(not correct))
        if ok or t.paid >= LIMIT:
            code = k if ok else None
            if not ok:
                operation = 'freeze'
            elif k in self.routes.values():
                operation = 'reuse'
            elif int(REQUIRES[k]) & ~self.kept():
                operation = 'expand'
            else:
                operation = 'readout'
            self.routes[key] = code
            if code is not None:
                self._activate(code)
            self.trial = self.key = None
            self.cost[operation] += 1
            return Outcome(key, code, t.paid, operation, float(t.score[k]), int(t.gain[k]))
        return None

