"""Find a legal single-bit certificate for a transfer proposal, without querying the teacher."""
from __future__ import annotations

from functools import lru_cache
import random

import numpy as np

from mqr.studies.dune_agent import DEPTHS, H, IMAGE, single
from mqr.studies.reef_guided import DISTANCES
from mqr.studies.reef_stream import Moments, Stream

ARMS = ('isolate', 'late_isolate', 'passive', 'late_passive', 'random', 'reset', 'queue')


@lru_cache(maxsize=1)
def table() -> tuple[np.ndarray, ...]:
    """[100,4950] bit-packed votes on lexicographically ordered unordered point pairs."""
    a, b = np.triu_indices(100, 1)
    by_ref = DISTANCES[IMAGE]
    codes = np.zeros((100, len(a)), np.uint8)
    for k in range(8):
        codes |= (by_ref[k, :, b].T < by_ref[k, :, a].T).astype(np.uint8) << k
    return a.astype(np.uint8), b.astype(np.uint8), codes


def votes(ref: int, pair: tuple[int, int]) -> int:
    """Vote bits are one when the second choice is closer, breaking ties by board index."""
    a, b = pair
    i, j = sorted(pair)
    n = i*(199-i)//2+j-i-1
    value = int(table()[2][ref, n])
    return value if a < b else value ^ 255


def isolate(board, ref: int, pair: tuple[int, int], mask: int, best: int,
            random_menu: list | None = None) -> tuple | None:
    """Pick an informative question. The board is only consulted for move legality."""
    targets = (1 << best, mask ^ (1 << best))
    if mask.bit_count() < 3 or not (mask & (1 << best)):
        raise ValueError('Need a proposed mapping and at least two competitors')
    if votes(ref, pair) & mask in targets:
        return pair
    if random_menu is not None:
        return next((q for q in random_menu if votes(ref, q) & mask in targets), None)
    a, b, codes = table()
    masked = codes[ref] & mask
    for i in np.flatnonzero((masked == targets[0]) | (masked == targets[1])):
        u, v = int(a[i]), int(b[i])
        if board.is_legal(u) and board.is_legal(v):
            return u, v
    return None


class Examiner(Stream):
    """Ask about a single legal variation only if it can certify the leading proposal."""

    def __init__(self, arm: str = 'isolate', worlds: dict | None = None):
        if arm not in ARMS or (arm == 'reset') != (worlds is not None):
            raise ValueError('Only the reset arm uses a partition into worlds')
        super().__init__('queue' if arm == 'queue' else 'stream')
        self.policy = arm.removeprefix('late_')
        self.worlds = worlds
        self.archive = {0: (self.words, self.index, self.memory)}
        self.receipts = []
        self.log = []  # Write-only audit data.
        self.review = None

    def activate(self, u: str) -> None:
        if self.worlds is not None:
            j = self.worlds[u]
            if j not in self.archive:
                self.archive[j] = ({}, {}, Moments())
            self.words, self.index, self.memory = self.archive[j]

    def begin(self, u: str, v: str, cue, fixed: int | None = None) -> None:
        self.activate(u)
        super().begin(u, v, cue, fixed)
        self.attempts = 0
        self.log.append([])

    def infer(self, u: str, v: str, cue) -> int:
        current = self.words, self.index, self.memory
        self.activate(u)
        try:
            return super().infer(u, v, cue)
        finally:
            self.words, self.index, self.memory = current

    def payload(self) -> int:
        return super().payload()+sum(
            m.size()+sum(len(k)+9 for k in d) for d, _, m in self.archive.values()
            if m is not self.memory) + (0 if self.worlds is None else 3*len(self.worlds))

    def request(self, board, pair: tuple, rng: random.Random, menu) -> tuple[int, bool]:
        a, pay = super().offer(pair)
        self.review = None
        one, answer, _ = self.pending
        question = pair
        tag = 0
        h = single(self.mask, H)
        if (self.policy != 'passive' and h is not None and self.guess.confidence > .5+1e-12
                and self.mask.bit_count() >= 3):
            self.attempts += 1
            self.count['inspect'] += 1
            pos = [v-1 for bank in self.state.banks for v in bank][DEPTHS[h]-1]
            assert 0 <= pos < 100
            extra = ([tuple(menu(board, rng, 2)) for _ in range(15)]
                     if self.policy == 'random' else None)
            candidate = isolate(board, pos, pair, self.mask >> (8*h), self.guess.best % 8, extra)
            if candidate is not None:
                question = candidate
                one = (votes(pos, question) << (8*h)) & self.mask
                answer = (one >> self.guess.best) & 1
                assert (one if answer else self.mask ^ one) == 1 << self.guess.best
                pay, tag = True, 1
                self.count['isolate'] += 1
            elif self.attempts <= 2 and self.turn <= 24:
                pay = False
                self.count['wait'] += 1
        self.pending = one, answer, pay
        if pay:
            self.review = question, answer
            self.log[-1].append([*pair, *question, tag])
            self.count['extra'] += question != pair
        return a, pay

    def settle(self, ok: bool | None) -> None:
        old = self.pending
        super().settle(ok)
        if ok is not None:
            self.receipts.append([self.turn, old[0], old[1], int(ok)])
