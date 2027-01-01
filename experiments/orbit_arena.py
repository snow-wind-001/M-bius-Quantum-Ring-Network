"""E10. Three order-sensitive episodes on one common, capture-free 10x10 board."""
from __future__ import annotations

from itertools import product
from numbers import Integral
import random

import numpy as np

from mqr.go import BLACK, WHITE, GoBoard
from mqr.studies.bridge_board import CANDIDATES

__all__ = ["Arena", "draw"]


def _distance(a: int, b: int) -> int:
    return abs(a // 10 - b // 10) + abs(a % 10 - b % 10)


# A two-step empty radius around each first action preserves both continuation
# menus. The ordering is the nearest-point, then lowest-index convention of E8.
_POINTS = tuple(p for p in range(100) if all(_distance(p, c) > 2 for c in CANDIDATES))
_QUADRANTS = {(up, right): tuple(p for p in _POINTS if (p >= 50, p % 10 >= 5) == (up, right))
              for up, right in product((False, True), repeat=2)}
_NEIGHBORS = tuple(tuple(q for q in range(100) if _distance(p, q) == 1) for p in range(100))
_WHITE = (3, 85)
_SECOND = ((5, 14), (94, 96))


def _signed(signs: np.ndarray) -> np.ndarray:
    x = np.asarray(signs)
    if x.shape != (16,) or x.dtype.kind not in "iuf" or not np.all((x == 1) | (x == -1)):
        raise ValueError("Expected 16 signed choices")
    return x


def _freeze(a: np.ndarray) -> np.ndarray:
    """A read-only array backed by immutable bytes, shared across policy forks."""
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class Arena:
    """One independent two-decision transaction over a shared physical layout.

    Each row has the same board before play. No point on that board has ever
    been vacated. A new stone therefore cannot recreate an earlier position.
    Replay each distinct committed branch once and map its result to every row
    on that branch. The teaching labels enter only in feedback().
    """

    def __init__(self, moves: np.ndarray, truth: np.ndarray, board: GoBoard):
        self.moves, self.truth = moves, truth
        self._root = board
        self._stage = "initial"
        self._branch: np.ndarray | None = None
        self._played: dict[int, GoBoard] = {}
        self._games: tuple[GoBoard, ...] = ()
        self._paid = 0

    def fork(self) -> Arena:
        """Share read-only observations and start a fresh, independent transaction."""
        return Arena(self.moves, self.truth, self._root)

    @property
    def complete(self) -> int:
        return sum(game.game_over for game in self._games)

    @property
    def paid(self) -> int:
        return self._paid

    def _require(self, stage: str) -> None:
        if self._stage != stage:
            raise RuntimeError(f"Expected {stage}, found {self._stage}")

    def play(self, action: np.ndarray) -> None:
        """Commit the first decisions. +1 selects 4 and -1 selects 95."""
        self._require("initial")
        branch = (_signed(action) < 0).astype(np.int64)
        played = {}
        for k in set(branch.tolist()):
            board = self._root.copy()
            result = board.play(CANDIDATES[k])
            if result.player != BLACK or result.captures:
                raise RuntimeError("Invalid black continuation")
            played[k] = board
        self._branch, self._played, self._stage = branch, played, "played"

    def reply(self) -> tuple[np.ndarray, np.ndarray]:
        """Make the actual white reply and return branch [16] and added points [16,2]."""
        self._require("played")
        replied = {}
        added = np.empty((16, 2), dtype=np.int64)
        for k, previous in self._played.items():
            board = previous.copy()
            reply = board.play(_WHITE[k])
            if (reply.player != WHITE or reply.captures or int(reply.action >= 50) != k
                    or not all(board.is_legal(p) for p in _SECOND[k])):
                raise RuntimeError("Invalid white reply or second action menu")
            added[self._branch == k] = board.move_history[-2:]
            replied[k] = board
        self._played, self._stage = replied, "replied"
        return self._branch.copy(), added

    def finish(self, second: np.ndarray) -> None:
        """Play the second black action and finish all 16 rows by two passes."""
        self._require("replied")
        choices = (_signed(second) < 0).tolist()
        paths = list(zip(self._branch.tolist(), choices))
        ends = {}
        for k, j in set(paths):
            board = self._played[k].copy()
            outcome = board.play(_SECOND[k][j])
            if outcome.player != BLACK or outcome.captures:
                raise RuntimeError("Invalid second black decision")
            board.play(board.pass_action)
            board.play(board.pass_action)
            if not board.game_over:
                raise RuntimeError("A continuation did not finish")
            ends[k, j] = board
        self._games = tuple(ends[key] for key in paths)
        self._stage = "finished"

    def feedback(self, labels: np.ndarray, mask: np.ndarray) -> list[bool]:
        """Once, after both decisions, return correctness in ascending requested order."""
        self._require("finished")
        if self.complete != 16:
            raise RuntimeError("Expected 16 terminal positions")
        y = _signed(labels)
        selected = np.asarray(mask)
        if selected.shape != (16,) or selected.dtype.kind != "b":
            raise ValueError("Expected a Boolean purchase mask of length 16")
        n = self.moves.shape[1]
        paid = []
        for i in np.flatnonzero(selected):
            point = self._games[i].move_history[n]
            if point != CANDIDATES[self._branch[i]]:
                raise RuntimeError("Committed first action differs from terminal history")
            paid.append(bool(point == CANDIDATES[int(y[i] < 0)]))
        self._paid, self._stage = len(paid), "settled"
        return paid


def _prefix(rng: random.Random) -> list[list[int]]:
    """Sample independent orientations once. Rejection only resamples point choices."""
    directions = [bool(rng.getrandbits(1)) for _ in range(6)]
    white = [rng.getrandbits(1) for _ in range(3)]
    for _ in range(10000):
        selected = [(rng.choice(_QUADRANTS[False, not right]),
                     rng.choice(_QUADRANTS[True, right])) for right in directions]
        occupied = {p for pair in selected for p in pair}
        # An empty neighbor for each stone suffices for every ordering.
        if len(occupied) == 12 and all(any(q not in occupied for q in _NEIGHBORS[p])
                                        for p in occupied):
            break
    else:
        raise RuntimeError("Could not construct a valid three-block layout")
    histories = []
    for black in product((0, 1), repeat=3):
        for flip in (0, 1):
            row = []
            for i, b in enumerate(black):
                x, y = selected[2*i:2*i+2]
                w = white[i] ^ flip
                row.extend((x[b], y[w], x[1-b], y[1-w]))
            histories.append(row)
    rng.shuffle(histories)
    return histories


def draw(seed: int, delay: int = 0) -> Arena:
    """Return int64 moves [16,12+delay] and evaluator-only signs [16,3,4].

    Each block records Black upper, Black right, White upper, White right at
    the color's first placement in that block. +1 means row/column >= 5.
    """
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Use a nonnegative integer seed")
    if (not isinstance(delay, Integral) or isinstance(delay, bool)
            or not 0 <= delay <= 30 or delay % 2):
        raise ValueError("Use an even delay from 0 to 30")
    rng = random.Random(int(seed))
    prefix = _prefix(rng)
    board = GoBoard(10)
    for point in prefix[0]:
        if board.play(point).captures:
            raise RuntimeError("Capture in three-block prefix")
    for _ in range(delay):
        points = [p for p in _POINTS if not board.board[p]]
        rng.shuffle(points)
        for p in points:
            if board.is_legal(p):
                trial = board.copy()
                if not trial.play(p).captures:
                    board = trial
                    break
        else:
            raise RuntimeError("No legal capture-free delay stone")
    if board.to_play != BLACK or not all(board.is_legal(p) for p in CANDIDATES):
        raise RuntimeError("Unavailable first-action menu")
    moves = np.asarray([row + board.move_history[12:] for row in prefix], dtype=np.int64)
    black, white = moves[:, :12:4], moves[:, 1:12:4]
    bits = np.stack((black >= 50, black % 10 >= 5, white >= 50, white % 10 >= 5), axis=2)
    return Arena(_freeze(moves), _freeze(2*bits.astype(np.int64)-1), board)
