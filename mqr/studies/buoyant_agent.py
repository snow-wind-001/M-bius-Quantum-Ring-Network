"""Learn typed move programs from post-move bits and overlapping language cues."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np

from mqr.go import GoBoard
from mqr.studies.shoal_agent import Memory
from mqr.studies.shore_go import State

DEPTHS = (1, 2, 16, 32)
SIZES = (6, 2, 4)
PROGRAMS = tuple(product(*(range(n) for n in SIZES)))
ALL = (1 << len(PROGRAMS)) - 1
MATCH = tuple(tuple(sum(1 << i for i, p in enumerate(PROGRAMS) if p[r] == k)
                    for k in range(n)) for r, n in enumerate(SIZES))
ARMS = ('active', 'local', 'resolved', 'ask', 'native', 'blind', 'fifo', 'late', 'static', 'table')


@dataclass(frozen=True)
class Cue:
    """A unit 1024-D vector and the frozen unlabelled language model option distribution."""
    vector: np.ndarray
    options: np.ndarray


def bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask -= bit


def project(mask: int, role: int) -> int:
    """Programs whose role value occurs at least once in mask."""
    return sum(group for group in MATCH[role] if group & mask)


def fixed(mask: int, role: int) -> int | None:
    label = PROGRAMS[(mask & -mask).bit_length()-1][role]
    return label if not mask & ~MATCH[role][label] else None


def propagate(domains: list[int], edges: dict[tuple, int]) -> tuple[list[int], int]:
    """Greatest arc-consistent domains below the initial domains, or raise on emptiness."""
    d = domains.copy()
    passes = 0
    while True:
        passes += 1
        changed = False
        for ids, raw in edges.items():
            a, b, c = ids
            mask = raw & d[a] & d[b] & d[c]
            if not mask:
                raise ValueError('No consistent program')
            for r, i in enumerate(ids):
                v = project(mask, r)
                if v != d[i]:
                    d[i] = v
                    changed = True
        if not changed:
            return d, passes


def measures(stones: list[int], point: int) -> tuple[int, ...]:
    """Six public board quantities, without access to a course name or earlier move list."""
    b = GoBoard(10)
    b.board = stones
    adjacent = [stones[j] for j in b._neighbors(point)]
    result, _, n = b._simulate_stone(point)
    chain, _ = b._group_and_liberties(result, point)
    r, c = divmod(point, 10)
    return (adjacent.count(0), adjacent.count(1), adjacent.count(-1), n, len(chain),
            min(r, 9-r, c, 9-c))


def votes(stones: list[int], pair: tuple[int, int], state: State) -> int:
    """Bit i gives the second-point vote for program i on feasible depths only."""
    a, b = (measures(stones, p) for p in pair)
    h = state.votes(pair)
    tie = sum(((h >> (2*(n-1))) & 1) << i for i, n in enumerate(DEPTHS) if n <= state.width)
    return sum((15 if x > y else 240 if x < y else tie*17) << (8*i)
               for i, (x, y) in enumerate(zip(a, b)))


class Student:
    """Monotone rule resolution. Provisional hypotheses cannot overwrite confirmed cues."""

    def __init__(self, arm: str = 'active'):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.index = {}
        self.cues: list[Cue] = []
        self.domain: list[int] = []
        self.edges: dict[tuple, int] = {}
        self.mem = [Memory(table=arm == 'table') for _ in SIZES]
        self.count = Counter()
        self.ring = State(32, arm == 'fifo')
        self.current = self.pending = None
        self.labels = {}
        self.semantic = arm not in ('native', 'blind', 'static')
        self.armed = False

    @staticmethod
    def key(role: int, cue: Cue) -> tuple:
        return role, cue.vector.tobytes()

    def _lookup(self, query: tuple[Cue, ...], register: bool) -> tuple:
        result = []
        for r, cue in enumerate(query):
            k = self.key(r, cue)
            if register and k not in self.index:
                self.index[k] = len(self.domain)
                self.cues.append(cue)
                self.domain.append(ALL)
            result.append(self.index.get(k, -1))
        return tuple(result)

    def _feasible(self, ids: tuple) -> int:
        support = self.edges.get(ids, ALL)
        for i in ids:
            if i >= 0:
                support &= self.domain[i]
        return support

    def _prior(self, query: tuple[Cue, ...]) -> np.ndarray:
        items = []
        for role, (n, x, mem) in enumerate(zip(SIZES, query, self.mem, strict=True)):
            p = x.options.copy() if self.arm != 'blind' else np.ones(n)/n
            if self.semantic and len(mem.keys):
                z = mem.scores(x.vector[None])[0, :n]
                # Only previously determined values train the readout. Never suppress an option.
                p = (p+.002) * np.exp(3.*(z-z.max()))
            p = .98 * p / p.sum() + .02/n
            items.append(p)
        a, b, c = items
        return (a[:, None, None]*b[None, :, None]*c[None, None, :]).ravel()

    def infer(self, query: tuple[Cue, ...]) -> tuple[int, int]:
        """Return the most likely code and its remaining support without registering a cue."""
        mask = self._feasible(self._lookup(query, False))
        probs = self._prior(query)
        return max(bits(mask), key=probs.__getitem__), mask

    def begin(self, query: tuple[Cue, ...]) -> None:
        if self.current is not None or self.pending is not None or len(query) != 3:
            raise ValueError('Expected a new three-field request')
        for x, n in zip(query, SIZES):
            if (x.vector.shape != (1024,) or x.vector.dtype != np.float64 or
                    not np.isclose(np.linalg.norm(x.vector), 1., rtol=0, atol=1.e-6)
                    or x.options.shape != (n,) or not np.isfinite(x.options).all()
                    or np.any(x.options < 0) or not np.isclose(x.options.sum(), 1.)):
                raise ValueError('Invalid semantic key or distribution')
        self.current = self._lookup(query, True)
        self.prior = self._prior(query)
        self.mask = self._feasible(self.current)
        self.n = self.audit = 0
        self.rejected = False
        self.armed = False
        self._predict()

    def _predict(self) -> None:
        self.best = max(bits(self.mask), key=self.prior.__getitem__)
        self.norm = sum(self.prior[j] for j in bits(self.mask))

    def open(self) -> None:
        if self.current is None or self.pending is not None:
            raise ValueError('No settled boundary')
        depth = max(n for n, block in zip(DEPTHS, MATCH[2]) if self.mask & block)
        width = 32 if self.arm == 'fifo' else max(8, depth)
        self.ring.resize(width)
        self.count['slots'] += width
        self.count['games'] += 1
        self.armed = True

    def push(self, point: int) -> None:
        if not self.armed:
            raise ValueError('Open a fresh game')
        if self.ring.filled == 32:
            self.ring.filled = 31
        self.ring.observe(point)

    def offer(self, stones: list[int], pair: tuple[int, int]) -> tuple[int, bool]:
        """Commit to an unfiltered action and fee before the teacher can answer."""
        if self.pending is not None or not self.armed:
            raise ValueError('Bad decision state')
        v = votes(stones, pair, self.ring)
        one = self.mask & v
        a = (v >> self.best) & 1
        pay = bool(one and one != self.mask and not self.rejected and self.arm != 'static')
        if pay and self.arm not in ('ask', 'blind'):
            p = sum(self.prior[j] for j in bits(one))/self.norm
            if min(p, 1.-p) < .04:
                self.audit += 1
                pay = self.audit % 4 == 0
                self.count['audited'] += int(pay)
        self.pending = v, a, pay
        self.count['actions'] += 1
        return a, pay

    def settle(self, feedback: bool | None) -> None:
        if self.pending is None:
            raise ValueError('No decision to settle')
        v, a, pay = self.pending
        if feedback is not None and (not pay or type(feedback) is not bool):
            raise ValueError('Verdict supplied without a purchase')
        self.pending = None
        if feedback is None:
            return
        self.n += 1
        self.count['paid'] += 1
        answer = a if feedback else 1-a
        mask = self.mask & (v if answer else ALL ^ v)
        if not mask:
            self.rejected = True
            return
        self.mask = mask
        self._predict()

    def finish(self) -> None:
        """Commit supported constraints atomically; no partial changes on a contradiction."""
        if self.current is None or self.pending is not None:
            raise ValueError('No lesson or unreturned decision')
        ids, self.current = self.current, None
        self.armed = False
        if self.arm in ('local', 'static'):
            self.domain.clear()
            self.index.clear()
            self.cues.clear()
            return
        if self.rejected or not self.n:
            return
        edges = dict(self.edges)
        edges[ids] = self.mask
        try:
            new, passes = propagate(self.domain, edges)
        except ValueError:
            self.count['rejected'] += 1
            return
        self.count['passes'] += passes
        # For singleton-only transfer, discard the unresolved factors and partial domains.
        if self.arm == 'resolved':
            for r, i in enumerate(ids):
                if fixed(new[i], r) is None:
                    new[i] = self.domain[i]
            edges.clear()
        edits = {}
        for (r, _), i in self.index.items():
            lab = fixed(new[i], r)
            if lab is not None and i not in self.labels:
                edits[i] = (r, lab)
        for i, (r, lab) in edits.items():
            memory = self.mem[r]
            step = memory.prepare(self.cues[i].vector, lab)
            memory.commit(step)
            self.labels[i] = lab
        self.domain = new
        self.edges = {k: m for k, m in edges.items() if m.bit_count() > 1}
        self.count['locked'] += len(edits)

    def payload(self) -> int:
        """Numeric state and byte keys, excluding Python container and allocator overhead."""
        return (sum(m.size() for m in self.mem) + sum(len(k[1]) for k in self.index)
                + sum(x.vector.nbytes + x.options.nbytes for x in self.cues)
                + len(self.domain)*6 + len(self.edges)*18 + len(self.labels)*5 + self.ring.width)
