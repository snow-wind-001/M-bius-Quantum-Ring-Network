"""10x10 history drills. The student sees four moves, then commits one black move.

Point 10*r+c uses zero-based rows and columns. For the task, upper means r >= 5
and right means c >= 5. No GTP rendering or numeric answer enters the observation.
"""

from __future__ import annotations

import random
from itertools import product

import numpy as np

from mqr.go import BLACK, WHITE, GoBoard

SIZE = 10
CANDIDATES = (4, 95)  # +1 and -1, respectively.
_QUADRANTS = {
    (upper, right): tuple(
        p for p in range(100)
        if p not in CANDIDATES and (p >= 50, p % 10 >= 5) == (upper, right)
    )
    for upper, right in product((False, True), repeat=2)
}
_History = tuple[int, int, int, int]
_Transitions = tuple[bytes, bytes]


def _moves(moves: np.ndarray) -> np.ndarray:
    rows = np.asarray(moves)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in "iu":
        raise ValueError("Expected an integer array of shape (N, 4)")
    if np.any((rows < 0) | (rows >= 100)):
        raise ValueError("Expected board points in [0, 99]")
    return rows


def labels(moves: np.ndarray, rule: int | np.ndarray) -> np.ndarray:
    """Offline oracle for (N, 4) histories. Return N signed int64 answers.

    Rules 0..3 ask upper black, upper white, right black, right white, always
    at the color's first move. 4..7 negate these. 8..9 ask same vertical and
    same horizontal half. 10..11 ask different halves in that order.
    """
    rows = _moves(moves)
    rules = np.asarray(rule)
    if rules.dtype.kind not in "iu" or rules.shape not in ((), (len(rows),)):
        raise ValueError("rule must be an integer scalar or one integer per row")
    if np.any((rules < 0) | (rules >= 12)):
        raise ValueError("Expected rule in [0, 11]")
    black, white = rows[:, 0], rows[:, 1]
    a, b = black >= 50, white >= 50
    c, d = black % 10 >= 5, white % 10 >= 5
    truth = (a, b, c, d, ~a, ~b, ~c, ~d, a == b, c == d, a != b, c != d)
    selected = truth[int(rules)] if rules.ndim == 0 else np.choose(rules.astype(np.intp), truth)
    return 2 * selected.astype(np.int64) - 1


def _check_quartet(histories: list[_History]) -> _Transitions:
    """Replay all histories and both possible fifth moves under situational superko."""
    reference = None
    for row in histories:
        board = GoBoard(SIZE)
        for move in row:
            if board.play(move).captures:
                raise RuntimeError("A drill must retain all four stones")
        state = board.position_key(), tuple(board.legal_moves())
        after = []
        for point in CANDIDATES:
            fork = board.copy()
            outcome = fork.play(point)
            if outcome.player != BLACK or fork.to_play != WHITE or outcome.captures:
                raise RuntimeError("Invalid fifth-move transition")
            after.append(bytes(stone + 1 for stone in fork.board))
        observed = state, (after[0], after[1])
        if reference is not None and reference != observed:
            raise RuntimeError("Quartet changed a position, legal mask or fifth-move result")
        reference = observed
    if reference is None:
        raise ValueError("Empty quartet")
    return reference[1]


class Drill:
    """One seeded stream. Draw exams and training windows from the same instance.

    Each window has four new disjoint layout identities, one per pair of diagonal
    orientations. Caching only fifth-move positions allows repeated scoring without
    rebuilding games. The cached boards are never used for a sixth move.
    """

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(int(seed))
        self._used: set[tuple[int, ...]] = set()
        self._branches: dict[_History, _Transitions] = {}

    def _diagonal(self, orientation: bool) -> tuple[int, int]:
        return (self._rng.choice(_QUADRANTS[True, orientation]),
                self._rng.choice(_QUADRANTS[False, not orientation]))

    def _quartet(self, black_right: bool, white_right: bool) -> list[_History]:
        for _ in range(10000):
            black = self._diagonal(black_right)
            white = self._diagonal(white_right)
            layout = tuple(sorted(black + white))
            if len(set(layout)) != 4 or layout in self._used:
                continue
            histories = [(black[i], white[j], black[1-i], white[1-j])
                         for i, j in product(range(2), repeat=2)]
            branches = _check_quartet(histories)
            self._used.add(layout)
            for row in histories:
                self._branches[row] = branches
            return histories
        raise RuntimeError("No fresh drill layout available")

    def draw(self) -> np.ndarray:
        """Return shuffled int64 moves of shape (16, 4), one row per four-bit word."""
        histories = []
        for b, w in product((False, True), repeat=2):
            histories.extend(self._quartet(b, w))
        words = {(a >= 50, b >= 50, a % 10 >= 5, b % 10 >= 5)
                 for a, b, _, _ in histories}
        if len(words) != 16:
            raise RuntimeError("Expected one example per first-move sign combination")
        self._rng.shuffle(histories)
        return np.asarray(histories, dtype=np.int64)

    def act(self, moves: np.ndarray, choices: np.ndarray, rule: int | np.ndarray) -> np.ndarray:
        """Commit signed choices (N,) on drawn histories and return binary rewards (N,).

        Both legal continuations have already been played on GoBoard clones.
        Select the actual fifth-move position before looking up the target.
        """
        rows = _moves(moves)
        actions = np.asarray(choices)
        if actions.shape != (len(rows),) or actions.dtype.kind not in "iuf":
            raise ValueError("Expected one signed choice per row")
        if not np.all((actions == 1) | (actions == -1)):
            raise ValueError("Choices must be +1 or -1")
        try:
            selected = [self._branches[tuple(row)][int(sign < 0)]
                        for row, sign in zip(rows.tolist(), actions.tolist())]
        except KeyError as exc:
            raise ValueError("History was not issued by this drill") from exc
        # Both candidates were empty before the move. Read the actually occupied one.
        positive = np.fromiter((board[CANDIDATES[0]] == BLACK + 1 for board in selected),
                               dtype=np.bool_, count=len(rows))
        return positive == (labels(rows, rule) > 0)
