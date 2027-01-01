"""Exact logit protection storing a small replay record instead of dense feature tensors."""
from __future__ import annotations

import numpy as np

from mqr.studies.reef_engine import Delay, GoBoard, Observation, pack, require, view
from mqr.studies.reef_engine_online import ANCHORS, Online, TEMP, batch_grad, one


def record(history: list, pair: list, direction: int) -> bytes:
    """Store a legal prefix (at most 48 moves), pair and canonical sign."""
    require(8 <= len(history) <= 48 and len(pair) == 2 and direction in (-1, 1),
            'old evidence')
    return bytes([len(history), *history, *pair, int(direction > 0)])


def decode(raw: bytes) -> tuple:
    """Each source judgment has an exact public board and eight-observation delay."""
    require(len(raw) >= 12 and len(raw) == raw[0] + 4 and raw[-1] in (0, 1), 'invalid ticket')
    b, delay = GoBoard(10), Delay(8)
    for p in raw[1:-3]:
        b.play(p)
        if p < 100:
            delay.push(p)
    return view(b, delay, list(raw[-3:-1])), 2 * raw[-1] - 1


class Compact(Online):
    """The same learner, retaining at most three old receipts after the switch."""

    def __init__(self, state: tuple, source: int):
        self.receipts = []
        self.waiting = None
        super().__init__('shared', state, source)
        self.persisted = self.size()

    def size(self) -> int:
        return super().size() + sum(map(len, self.receipts))

    def observe(self, history: list, pair: list, obs: Observation, code: int,
                review: bool = False) -> tuple:
        answer = self.offer(obs, code, review)
        if not self.switched and answer[1]:
            self.waiting = record(history, pair, self.pending[2])
        return answer

    def settle(self, outcome: int | None) -> float:
        step = super().settle(outcome)
        if self.examples:
            _, canonical = self.examples.pop()
            require(self.waiting is not None, 'missing historical record')
            self.receipts.append(self.waiting[:-1] + bytes([int(canonical > 0)]))
        self.waiting = None
        self.persisted = max(self.persisted, self.size())
        return step

    def switch(self) -> None:
        require(not self.switched and not self.pending and not self.examples, 'switch')
        self.switched = True
        candidates = []
        for i, ticket in enumerate(self.receipts):
            a, y = decode(ticket)
            z, _ = one(self.w, a, self.source)
            if z * y > 0:
                candidates.append((abs(z), i))
        selected, grads = [], []
        for _, i in sorted(candidates):
            _, g = one(self.w, decode(self.receipts[i])[0], self.source)
            if np.linalg.matrix_rank(np.array(grads + [g])) > len(grads):
                selected.append(self.receipts[i])
                grads.append(g)
            if len(selected) == ANCHORS:
                break
        self.receipts = selected
        if self.receipts:
            self.anchors = ()
            self.targets = self.constraint(self.w)[0]
        self.persisted = max(self.persisted, self.size())

    def constraint(self, w: np.ndarray) -> tuple:
        data = pack([decode(e)[0] for e in self.receipts])
        return batch_grad(w, data, self.source, TEMP[self.source])

