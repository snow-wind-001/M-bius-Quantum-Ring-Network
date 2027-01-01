"""E31. Transport private language conventions using only certified relative maps."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import permutations

import numpy as np

from mqr.studies.tidal_loop import ROT, VECTORS

# Natural operation ids 0,1,2,3 mean keep, flip, white and black.
BITS = (2, 1, 0, 3)
ACTION = tuple(BITS.index(i) for i in range(4))
LINEAR = tuple((0, *p) for p in permutations((1, 2, 3)))
PROGRAM = tuple(tuple(v ^ b for v in a) for a in LINEAR for b in range(4))
ALL = tuple(range(24))
REPLY = tuple(tuple((v >> c) & 1 for v in p for c in (0, 1)) for p in PROGRAM)
FRAME = []
for linear in LINEAR:
    perm = np.eye(3, dtype=np.int8)[:, np.array(linear[1:])-1]
    FRAME.append(perm * int(round(np.linalg.det(perm))))


def compose(a: tuple, b: tuple) -> tuple:
    return tuple(a[i] for i in b)


def inverse(a: tuple) -> tuple:
    return tuple(a.index(i) for i in range(len(a)))


def translate(a: tuple, table: int, code: int) -> int:
    """Apply the table indexed by a natural-language operation id to an input bit."""
    return (a[BITS[table]] >> code) & 1


def execute(program: int, words: tuple, initial: int, mode: str = 'ring') -> int:
    """An emission is chosen from the translated truth table, then written by a rotation."""
    if mode not in ('ring', 'direct', 'cut') or initial not in (0, 1):
        raise ValueError('Invalid state or intervention')
    p = PROGRAM[program]
    h = VECTORS[initial]
    c = initial
    for label in words:
        old = initial if mode == 'cut' else c
        c = translate(p, label, old)
        if mode == 'ring':
            h = ROT[c-old] @ h
            c = int(np.argmax(VECTORS @ h))
    return c


@lru_cache(None)
def tree(possible: tuple) -> tuple[int, int]:
    """Sum of remaining depths under a uniform law, and the optimal next binary test."""
    if not possible:
        raise ValueError('No explanation')
    if len(possible) == 1:
        return 0, -1
    choices = []
    for q in range(8):
        left = tuple(i for i in possible if not REPLY[i][q])
        if 0 < len(left) < len(possible):
            right = tuple(i for i in possible if REPLY[i][q])
            choices.append((len(possible) + tree(left)[0] + tree(right)[0], q))
    return min(choices)


class Network:
    """One edge per fully identified program. New predictions cannot certify their own premises."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.links = {}

    def transport(self, a: int, b: int) -> tuple:
        """All shortest paths vote. Shared edges and repeated votes do not imply independence."""
        now = [(a, LINEAR[0] if self.direct else FRAME[0])]
        seen = {a}
        while now:
            found = Counter()
            nxt = []
            for u, h in now:
                if u == b:
                    p = h if self.direct else (0, *(np.argmax(np.abs(h), axis=0)+1).tolist())
                    found[LINEAR.index(p)] += 1
                else:
                    for v, op in self.links.get(u, {}).items():
                        if v not in seen:
                            nxt.append((v, compose(LINEAR[op], h) if self.direct else FRAME[op] @ h))
            if found:
                return min(found, key=lambda k: (-found[k], k)), sum(found.values())
            seen.update(v for v, _ in nxt)
            now = nxt
        return None, 0

    def publish(self, a: int, b: int, lesson: Lesson) -> bool:
        if a == b or b in self.links.get(a, {}):
            raise ValueError('Invalid new edge')
        if len(lesson.keep) != 1 or lesson.pending is not None:
            return False
        op = lesson.best // 4
        self.links.setdefault(a, {})[b] = op
        self.links.setdefault(b, {})[a] = LINEAR.index(inverse(LINEAR[op]))
        return True


class Lesson:
    """Claim exactly one of 24 candidate permutations. Each correction is one action verdict."""

    def __init__(self, prior: int | None, check: bool = True):
        if prior is not None and prior not in range(6):
            raise ValueError('Unknown linear part')
        self.prior, self.check = prior, check
        self.keep, self.pending = ALL, None
        self.steps = 0

    @property
    def best(self) -> int:
        return next((i for i in self.keep if i//4 == self.prior), self.keep[0])

    def next_question(self) -> int:
        """Return 2*x+c, where x is a public two-bit truth table and c the initial color."""
        if self.pending is not None:
            raise ValueError('Pending answer')
        if len(self.keep) == 1:
            return -1
        if self.prior is not None and self.best//4 == self.prior:
            if self.steps < 2:
                return self.steps
            if self.steps >= 3 or not self.check:
                return -1
        return tree(self.keep)[1]

    def commit(self, q: int, votes: tuple) -> int:
        """Only identifying pairs are allowed. Store what was actually chosen before grading."""
        if q < 0 or q != self.next_question() or sorted(votes) != [0, 1]:
            raise ValueError('Out-of-order exercise')
        bit = REPLY[self.best][q]
        self.pending = (q, bit)
        return votes[bit]

    def grade(self, correct: bool) -> None:
        if self.pending is None or type(correct) is not bool:
            raise ValueError('Expected one verdict')
        q, bit = self.pending
        keep = tuple(i for i in self.keep if (REPLY[i][q] == bit) == correct)
        if not keep:
            raise ValueError('Conflicting evidence')
        self.keep, self.pending = keep, None
        self.steps += 1


class Reader:
    """Shared ridge learner. A version is a prefix of paid records, not a copy of every matrix."""

    def __init__(self, bank: tuple):
        self.x, self.base = bank
        self.paid = {}
        self.w = np.zeros((self.x.shape[1], 4))

    def learn(self, rows: dict) -> float:
        """Accept complete verdict pairs. Fitting never calls an exam, future keys or a teacher."""
        if not rows or self.paid.keys() & rows.keys():
            raise ValueError('Expected new public keys')
        full = {**self.paid, **rows}
        keys = list(full)
        x = self.x[keys]
        y = np.eye(4)[list(full.values())] - .25 - self.base[keys]
        w = x.T @ np.linalg.solve(x @ x.T + .4*np.eye(len(x)), y)
        if not np.all(np.isfinite(w)):
            raise ArithmeticError('Nonfinite update')
        delta = float(np.linalg.norm(self.w - w))
        self.paid, self.w = full, w
        return delta

    def resolve(self, keys: list) -> tuple:
        """Private certified public interpretations override the fitted semantic prior."""
        pred = (self.base[keys] + self.x[keys] @ self.w).argmax(1).tolist()
        return tuple(self.paid.get(k, p) for k, p in zip(keys, pred))
