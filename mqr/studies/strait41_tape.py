"""E41. Causal 10x10 Go features from a sixteen-ply orthogonal delay or FIFO."""

from __future__ import annotations

import numpy as np

from mqr.go import GoBoard

WINDOW = 16
BASE = 16
NAMES = (
    'stone', 'occupied', 'edge_distance', 'corner_distance', 'density',
    'signed_chain_scale', 'signed_liberties', 'atari', 'two_liberties', 'three_liberties',
    'black_capture', 'white_capture', 'near', 'middle', 'far', 'diffusion',
    *(f'event_{i}' for i in range(1, 9)),
    *(f'board_{i}' for i in (1, 2, 3, 4, 8)),
    'simple_ko', 'recent_capture', 'pass',
)

# Walsh basis and signed cyclic shift, in exact dyadic arithmetic.
_FRAME = np.ones((1, 1), np.float32)
for _ in range(4):
    _FRAME = np.block([[_FRAME, _FRAME], [_FRAME, -_FRAME]])
_FRAME /= 4.
_SHIFT = np.roll(np.eye(WINDOW, dtype=np.float32), 1, axis=0)
_SHIFT[0, -1] = -1.
TURN = _FRAME @ _SHIFT @ _FRAME.T

_POINTS = np.arange(100)
_R, _C = divmod(_POINTS, 10)
_X, _Y = np.minimum(_R, 9-_R), np.minimum(_C, 9-_C)
_EDGE = np.minimum(_X, _Y) / 4.
_CORNER = (_X + _Y) / 8.
_DIST = (_R[:, None]-_R)**2 + (_C[:, None]-_C)**2
_AVERAGE = (_DIST == 1).astype(np.float64)
_AVERAGE /= _AVERAGE.sum(1, keepdims=True)
_KERNEL = np.exp(-_DIST / np.array([2., 6., 20.])[:, None, None])
for _constant in (_FRAME, TURN, _AVERAGE, _KERNEL):
    _constant.setflags(write=False)


def _shape(stones: np.ndarray, out: np.ndarray) -> None:
    """Fill [16,100] using only this position; no teacher or move-order inputs."""
    board = GoBoard(10)
    board.board = stones.tolist()
    out[0] = stones
    out[1] = np.abs(stones)
    out[2] = _EDGE
    out[3] = _CORNER
    out[4] = out[1].mean()
    strength = np.array(stones, np.float64)
    seen = set()
    for i in np.flatnonzero(stones):
        if i in seen:
            continue
        chain, liberties = board._group_and_liberties(board.board, int(i))
        seen.update(chain)
        ids = list(chain)
        color = board.board[i]
        n = len(liberties)
        out[5, ids] = color * min(len(chain), 8) / 8.
        out[6, ids] = color * min(n, 6) / 6.
        if n <= 3:
            out[6+n, ids] = color
        if n == 1:
            # Captures available ignoring superko, an entirely local observation.
            out[10 if color < 0 else 11, next(iter(liberties))] += len(chain)
        strength[ids] *= min(1., n / 3.)
    np.minimum(out[10:12], 4., out=out[10:12])
    out[10:12] /= 4.
    out[12:15] = (_KERNEL @ strength) / (.75 + _KERNEL @ out[1].astype(float))
    wave = strength
    empty = 1. - out[1]
    for _ in range(8):
        wave = strength + empty * (_AVERAGE @ wave)
    out[15] = wave


class Tape:
    """Keep 16 exact post-action packets of 100 values in either representation."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.state = np.zeros((WINDOW, 100), np.float32)
        self.count = 0

    def play(self, board: GoBoard, point: int) -> None:
        """Play an action on the supplied board and immediately store the public result."""
        if board.size != 10 or len(board.move_history) != self.count:
            raise ValueError('expected a sequential 10x10 board')
        if not isinstance(point, (int, np.integer)) or not 0 <= point <= 100:
            raise ValueError('invalid point')
        point = int(point)
        before = board.board
        result = board.play(point)
        packet = np.asarray(board.board, np.float32)
        if point != 100:
            packet[point] = 2 * result.player
        if result.captures:
            # GoBoard.play replaces the entire list when a placement succeeds.
            freed = (np.asarray(before) != 0) & (packet == 0)
            code = 3
            if result.captures == 1:
                chain, libs = board._group_and_liberties(board.board, point)
                if len(chain) == len(libs) == 1:
                    code = 4
            packet[freed] = code * result.player
        if self.direct:
            self.state[1:] = self.state[:-1]
            self.state[0] = packet
        else:
            # Undo the signed wrap only in the write direction. Other ages rotate.
            write = packet + _FRAME[:, -1] @ self.state
            self.state = TURN @ self.state + _FRAME[:, :1] * write
        self.count += 1

    def read(self) -> np.ndarray:
        """Return float32 [3,32,10,10] after the current, fourth and eighth previous ply."""
        if self.count < 8 or self.count % 2:
            raise ValueError('expected an even number of plies, at least eight')
        rows = self.state if self.direct else _FRAME.T @ self.state
        marks = np.abs(rows)
        sign = np.sign(rows)
        events = sign * ((marks == 2) | (marks >= 3))
        planes = np.zeros((3, len(NAMES), 100), np.float32)
        for view, age in zip(planes, (0, 4, 8)):
            stones = sign[age] * (marks[age] < 3)
            _shape(stones, view[:BASE])
            delta = events[age:age+8]
            view[16:24] = delta * np.where(marks[age:age+8] >= 3, .5, 1.)
            view[24:29] = stones - np.cumsum(delta, axis=0)[[0, 1, 2, 3, 7]]
            view[29] = marks[age] == 4
            view[30] = sign[age] * (marks[age] >= 3)
            view[31] = age < self.count and not np.any(marks[age] == 2)
        return planes.reshape(3, len(NAMES), 10, 10)


def encode(history: list[int], direct: bool = False) -> np.ndarray:
    """Legal Go prefix -> [3,32,10,10] float32, black positive, 100 denotes a pass."""
    tape = Tape(direct)
    board = GoBoard(10)
    for point in history:
        tape.play(board, point)
    return tape.read()
