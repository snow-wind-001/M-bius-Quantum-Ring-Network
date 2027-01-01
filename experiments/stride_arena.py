"""E11. A complete five-bit intervention window on a capture-free 10x10 Go board."""
from __future__ import annotations

from itertools import product
from numbers import Integral
import random

import numpy as np

from experiments.orbit_arena import Arena as _Orbit
from experiments.orbit_arena import _NEIGHBORS, _POINTS, _QUADRANTS, _freeze
from mqr.go import BLACK, GoBoard
from mqr.studies.bridge_board import CANDIDATES

__all__ = ["Arena", "draw"]
_ORDERS = tuple(product((0, 1), repeat=5))


def _signed(values: np.ndarray) -> np.ndarray:
    a = np.asarray(values)
    if a.shape != (32,) or a.dtype.kind not in "iuf" or not np.all((a == 1) | (a == -1)):
        raise ValueError("Expected 32 signed choices")
    return a


class Arena:
    """A 32-row transaction sharing one layout and the E10 legal continuation rules."""

    def __init__(self, moves: np.ndarray, truth: np.ndarray, board: GoBoard):
        self.moves, self.truth = moves, truth
        self._root = board
        # Two synchronous 16-row sub-batches. Validate the whole input before
        # committing either half. The E10 controller clones its root on play.
        self._parts = tuple(_Orbit(moves[i:i+16], truth[i:i+16], board) for i in (0, 16))
        self._stage = "initial"

    def _require(self, stage: str) -> None:
        if self._stage != stage:
            raise RuntimeError(f"Expected {stage}, found {self._stage}")

    def fork(self) -> Arena:
        """Create an independent transaction without regenerating the shared layout."""
        return Arena(self.moves, self.truth, self._root)

    @property
    def paid(self) -> int:
        return sum(p.paid for p in self._parts)

    @property
    def complete(self) -> int:
        return sum(p.complete for p in self._parts)

    def play(self, action: np.ndarray) -> None:
        """Commit 32 first black choices. +1 selects 4, -1 selects 95."""
        self._require("initial")
        a = _signed(action)
        for i, part in zip((0, 16), self._parts):
            part.play(a[i:i+16])
        self._stage = "played"

    def reply(self) -> tuple[np.ndarray, np.ndarray]:
        """Return actual white branch [32] and the two played points [32,2]."""
        self._require("played")
        branches, additions = zip(*(part.reply() for part in self._parts))
        self._stage = "replied"
        return np.concatenate(branches), np.vstack(additions)

    def finish(self, second: np.ndarray) -> None:
        """Commit 32 second choices and play the two ending passes on each path."""
        self._require("replied")
        b = _signed(second)
        for i, part in zip((0, 16), self._parts):
            part.finish(b[i:i+16])
        self._stage = "finished"

    def feedback(self, labels: np.ndarray, mask: np.ndarray) -> list[bool]:
        """Settle once after both decisions. Return first-action verdicts in row order."""
        self._require("finished")
        if self.complete != 32:
            raise RuntimeError("Expected 32 terminal positions")
        y, buy = _signed(labels), np.asarray(mask)
        if buy.shape != (32,) or buy.dtype.kind != "b":
            raise ValueError("Expected a Boolean purchase mask of length 32")
        verdicts = []
        for i, part in zip((0, 16), self._parts):
            verdicts.extend(part.feedback(y[i:i+16], buy[i:i+16]))
        self._stage = "settled"
        return verdicts


def _safe(points: set[int]) -> bool:
    """One retained liberty per stone suffices for every ordering of all twenty."""
    return all(any(q not in points for q in _NEIGHBORS[p]) for p in points)


def _layout(rng: random.Random, directions: list[bool]) -> list[tuple[int, int]]:
    """Uniform distinct physical points within each prescribed quadrant."""
    for _ in range(10000):
        pools = {key: list(points) for key, points in _QUADRANTS.items()}
        for pool in pools.values():
            rng.shuffle(pool)
        pairs = [(pools[False, not right].pop(), pools[True, right].pop()) for right in directions]
        if _safe({point for pair in pairs for point in pair}):
            return pairs
    raise RuntimeError("Unable to preserve a liberty for each initial stone")


def _prefix(seed: int) -> list[list[int]]:
    # Independent streams keep interval orientations, white order and row
    # permutation unchanged if physical point rejection takes more attempts.
    direction_rng = random.Random(8*seed)
    white_rng = random.Random(8*seed+1)
    directions = [bool(direction_rng.getrandbits(1)) for _ in range(10)]
    white = [white_rng.getrandbits(1) for _ in range(5)]
    pairs = _layout(random.Random(8*seed+2), directions)
    histories = []
    for order in _ORDERS:
        row = []
        for block, (b, w) in enumerate(zip(order, white)):
            x, y = pairs[2*block], pairs[2*block+1]
            row.extend((x[b], y[w], x[1-b], y[1-w]))
        histories.append(row)
    random.Random(8*seed+3).shuffle(histories)
    return histories


def draw(seed: int, delay: int = 0) -> Arena:
    """Return moves [32,20+delay] and evaluator-only signs [32,5,4], both int64.

    BU, BR, WU, WR describe the first placement of each color in that block.
    Upper means row >= 5 and right means column >= 5. True is +1, false -1.
    """
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Use a nonnegative integer seed")
    if (not isinstance(delay, Integral) or isinstance(delay, bool)
            or not 0 <= delay <= 24 or delay % 2):
        raise ValueError("Use an even delay from 0 to 24")
    seed = int(seed)
    histories = _prefix(seed)
    board = GoBoard(10)
    for p in histories[0]:
        if board.play(p).captures:
            raise RuntimeError("Capture in the initial five blocks")
    rng = random.Random(8*seed+4)
    free = [p for p in _POINTS if not board.board[p]]
    for _ in range(delay):
        # A partial Fisher-Yates draw samples without replacement on this move.
        for k in range(len(free)-1, -1, -1):
            i = rng.randrange(k+1)
            free[k], free[i] = free[i], free[k]
            p = free[k]
            if board.is_legal(p):
                trial = board.copy()
                if not trial.play(p).captures:
                    board = trial
                    free[k] = free[-1]
                    free.pop()
                    break
        else:
            raise RuntimeError("No legal capture-free delay stone")
    if board.to_play != BLACK or not all(board.is_legal(p) for p in CANDIDATES):
        raise RuntimeError("Invalid first-action menu")
    moves = np.asarray([row+board.move_history[20:] for row in histories], dtype=np.int64)
    black, white = moves[:, :20:4], moves[:, 1:20:4]
    truth = np.stack((black >= 50, black % 10 >= 5, white >= 50, white % 10 >= 5), axis=2)
    return Arena(_freeze(moves), _freeze(2*truth.astype(np.int64)-1), board)
