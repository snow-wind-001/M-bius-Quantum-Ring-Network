"""Causal transfer between learned coordinate frames on a 10x10 Go board."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from mqr.studies.buoyant_agent import Cue, DEPTHS, bits
from mqr.studies.shoal_agent import Memory
from mqr.studies.shore_go import DIST, State

# Column vectors in (row, column) coordinates. Rotate clockwise after optional mirroring.
ROT = np.array([[0, 1], [-1, 0]], dtype=np.int8)
MIRROR = np.diag([1, -1]).astype(np.int8)
EYE = np.eye(2, dtype=np.int8)
GROUP = np.stack([np.linalg.matrix_power(ROT, k) @ s for s in (EYE, MIRROR) for k in range(4)])
INV = tuple(int(np.all(GROUP == g.T, axis=(1, 2)).argmax()) for g in GROUP)
XY = np.array([divmod(j, 10) for j in range(100)], dtype=np.int8)
IMAGE = ((GROUP @ (2*XY.T-9) + 9)//2).transpose(0, 2, 1) @ np.array([10, 1])
MUL = tuple(tuple(int(np.all(GROUP == a @ b, axis=(1, 2)).argmax()) for b in GROUP) for a in GROUP)
FULL = (1 << 32)-1
H = tuple(255 << (8*h) for h in range(4))
T = tuple(0x01010101 << k for k in range(8))
ARMS = ('transfer', 'shuffle', 'separate', 'frequency', 'rigid', 'certify', 'late',
        'blind', 'queue', 'table', 'abelian')


def rotate(path: tuple[int, ...], backwards: bool = False, table: bool = False) -> int:
    """Apply each learned orthogonal map in sequence or compile with a discrete table."""
    order = path[::-1] if backwards else path
    if table:
        z = 0
        for k in order:
            z = MUL[k][z]
        return z
    v = EYE
    for k in order:
        v = GROUP[k] @ v
    return int(np.all(GROUP == v, axis=(1, 2)).argmax())


def path_of(graph: dict, source: str, target: str) -> tuple:
    """Shortest confirmed walk, with deterministic ordering independent of node names."""
    q = deque([(source, ())])
    seen = {source}
    while q:
        u, path = q.popleft()
        for v, k in graph.get(u, {}).items():
            if v == target:
                return path + (k,)
            if v not in seen:
                q.append((v, path+(k,)))
                seen.add(v)
    return ()


def single(mask: int, groups: tuple) -> int | None:
    for i, g in enumerate(groups):
        if mask & g == mask:
            return i
    return None


def candidates(state: State, pair: tuple, mask: int) -> int:
    """Return second-action bits for the four lags and their eight possible mappings."""
    a, b = pair
    if state.filled != 32 or a == b or not (0 <= a < 100 and 0 <= b < 100):
        raise ValueError('A full prefix and two distinct options are required')
    history = [p-1 for bank in state.banks for p in bank]
    votes = 0
    for j, lag in enumerate(DEPTHS):
        if mask & H[j]:
            p = history[lag-1]
            for k in bits((mask >> (8*j)) & 255):
                d = DIST[IMAGE[k, p]]
                if d[b] < d[a] or (d[b] == d[a] and b < a):
                    votes |= 1 << (8*j+k)
    return votes


@dataclass(frozen=True)
class Guess:
    best: int
    mask: int
    confidence: float
    path: tuple
    hypotheses: tuple


class Learner:
    """One student's evolving state. No access to labels until settle, no board log."""

    def __init__(self, arm: str = 'transfer'):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.maps = {}
        self.memory = Memory()
        self.words = {}
        self.partial = {}
        self.count = Counter()
        self.weights = np.full(3, 1/3)
        self.freq = np.ones(8)
        self.state = State(32, arm == 'queue')
        self.current = self.pending = None
        self.opened = False

    def _key(self, cue: Cue) -> int | None:
        key = cue.vector.tobytes()
        if key not in self.words:
            return None
        if self.arm == 'table':
            return self.words[key]
        return int(self.memory.scores(cue.vector[None])[0].argmax())

    def _proposal(self, u: str, v: str, cue: Cue) -> tuple:
        mask = self.partial.get((u, v, cue.vector.tobytes()), FULL)
        h = self._key(cue)
        if h is not None:
            mask &= H[h]
        path = path_of(self.maps, u, v)
        if len(path) == 1:
            mask &= T[path[0]]
        h_prior = (.98*cue.options+.005) if self.arm != 'blind' else np.full(4, .25)
        mix = np.full((3, 8), .125)
        if len(path) > 1:
            order = tuple(sorted(path)) if self.arm == 'abelian' else path
            for i in (0, 1):
                k = rotate(order, bool(i), self.arm == 'table')
                mix[i] *= .05
                mix[i, k] += .95
        g = self.weights @ mix
        if self.arm == 'frequency':
            g = self.freq/self.freq.sum()
        elif self.arm == 'separate':
            g = mix[2]
        elif self.arm == 'rigid':
            g = mix[0]
        if not mask:
            raise ValueError('The requested combination contradicts a confirmed value')
        return mask, np.outer(h_prior, g).ravel(), path, mix

    def infer(self, u: str, v: str, cue: Cue) -> int:
        """Score a held-out query without modifying the active learner."""
        mask, p, _, _ = self._proposal(u, v, cue)
        return max(bits(mask), key=p.__getitem__)

    def begin(self, u: str, v: str, cue: Cue, fixed: int | None = None) -> None:
        if (self.current or self.pending or not u or not v or u == v or
                fixed is not None and not 0 <= fixed <= 32):
            raise ValueError('Invalid course or unfinished lesson')
        if (cue.vector.shape != (1024,) or cue.vector.dtype != np.float64
                or abs(np.linalg.norm(cue.vector)-1) > 1e-6 or not np.isfinite(cue.vector).all()
                or cue.options.shape != (4,) or not np.isclose(cue.options.sum(), 1)
                or not np.all(cue.options >= 0)):
            raise ValueError('Invalid language input')
        self.mask, self.prior, self.path, self.mix = self._proposal(u, v, cue)
        self.current = (u, v, cue)
        self.fixed = fixed
        self.paid = self.turn = 0
        self._rank()

    def _rank(self) -> None:
        best = max(bits(self.mask), key=self.prior.__getitem__)
        self.guess = Guess(best, self.mask, self.prior[best]/sum(self.prior[i] for i in bits(self.mask)),
                           self.path, tuple(self.weights))

    def open(self) -> None:
        if not self.current or self.pending or self.turn not in (0, 16):
            raise ValueError('A new board requires a settled boundary')
        w = max(8, max(d for d, group in zip(DEPTHS, H) if self.mask & group))
        self.state.resize(32 if self.arm == 'queue' else w)
        self.count['slots'] += self.state.width
        self.count['boards'] += 1
        self.opened = True

    def push(self, p: int) -> None:
        if not self.opened or type(p) is not int or not 0 <= p < 100:
            raise ValueError('Invalid move')
        self.state.filled = min(self.state.filled, 31)
        self.state.observe(p)

    def offer(self, pair: tuple) -> tuple[int, bool]:
        if not self.opened or self.pending or self.turn >= 32:
            raise ValueError('No open turn')
        one = candidates(self.state, pair, self.mask)
        best = self.guess.best
        a = (one >> best) & 1
        n = self.mask.bit_count()
        dropped = (self.mask ^ one if a else one).bit_count()
        other = min(dropped, n-dropped)
        if self.fixed is not None:
            buy = self.turn < self.fixed
        elif not other:
            buy = False
        elif (self.arm != 'certify' and self.paid and single(self.mask, H) is not None
              and self.guess.confidence >= .975):
            buy = False
        elif self.turn >= 23:
            buy = True
        elif self.guess.confidence >= .5 and n >= 3:
            buy = dropped >= (n-1)*(.65 if self.turn < 12 else .45)
        else:
            buy = other >= n*(.32 if self.turn < 12 else .20)
        self.pending = (one, a, bool(buy))
        self.count['choices'] += 1
        self.turn += 1
        return a, bool(buy)

    def settle(self, ok: bool | None) -> None:
        if self.pending is None:
            raise ValueError('No outstanding decision')
        one, a, buy = self.pending
        if ok is not None:
            if not buy or type(ok) is not bool:
                raise ValueError('Unexpected answer')
            keep = one if a == ok else self.mask ^ one
            if not keep:
                raise ValueError('Answer inconsistent with purchased evidence')
            self.paid += 1
            self.count['paid'] += 1
            self.mask = keep
            self._rank()
        self.pending = None

    def finish(self) -> None:
        """Only singleton dimensions become official. Unconfirmed masks stay local."""
        if self.current is None or self.pending is not None:
            raise ValueError('Cannot finish')
        u, v, cue = self.current
        idx = (u, v, cue.vector.tobytes())
        g = single(self.mask, T)
        h = single(self.mask, H)
        if self.paid:
            if h is not None and self._key(cue) is None:
                if self.arm != 'table':
                    self.memory.commit(self.memory.prepare(cue.vector, h))
                self.words[idx[2]] = h
                self.count['word'] += 1
            if g is not None and v not in self.maps.get(u, {}):
                self.maps.setdefault(u, {})[v] = g
                self.maps.setdefault(v, {})[u] = INV[g]
                self.freq[g] += 1
                self.count['edge'] += 1
            if len(self.path) > 1 and idx not in self.partial:
                # One update per new proposal. Sum over still feasible matrices.
                possible = [i for i in range(8) if self.mask & T[i]]
                mass = self.mix[:, possible].sum(1)
                z = self.weights * mass
                self.weights = .98*z/z.sum()+.02/3
                self.count['trials'] += 1
            if g is not None and h is not None:
                self.partial.pop(idx, None)
            else:
                self.partial[idx] = self.mask
        self.current = None
        self.opened = False

    def payload(self) -> int:
        """Logical bytes for FP64, uint16 view names and integer indexes, not RSS."""
        return (self.memory.size()+sum(len(k)+1 for k in self.words)
                +sum(len(k[2])+8 for k in self.partial)
                +sum(len(r)*3+2 for r in self.maps.values())+self.freq.nbytes
                +self.weights.nbytes+self.state.width)

