"""Zero-teacher-initialized pairwise preference learning from paid, post-action bits."""

from __future__ import annotations

import numpy as np

from mqr.go import GoBoard
from mqr.studies.keel_agent import Delay

ARMS = ('active', 'local', 'pooled', 'periodic')
SHADOW = ('matched', 'unprotected', 'fixed')
POINTS = np.arange(100)
DIST = (POINTS // 10 - POINTS[:, None] // 10) ** 2 + (POINTS % 10 - POINTS[:, None] % 10) ** 2
WIDTH = 16
PRIOR = 1.0


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def features(b: GoBoard, d: Delay, pair: list) -> np.ndarray:
    """Unit [16] public difference. No GTP coordinates, learned proxy or menu search."""
    require(b.size == 10 and len(d.rows) == 8 and min(d.rows) > 0, 'board history')
    board = np.asarray(b.board)
    recent = np.asarray(d.rows) - 1

    def at(a: int) -> np.ndarray:
        _, capture, libs = b._simulate_stone(a)
        edge = min(a % 10, 9 - a % 10, a // 10, 9 - a // 10)
        close = DIST[a] == 1
        near = DIST[a] <= 5
        friends, rivals = board == b.to_play, board == -b.to_play
        eye = np.all(friends[close])
        last = DIST[a, recent]
        return np.array(
            [
                1.1 * float(edge == 0),
                0.5 * float(edge == 1),
                min(edge, 3) * 0.22,
                0.55 * float(edge in (2, 3)),
                1.4 * min(1, capture),
                float(libs <= 1),
                0.15 * min(libs, 5),
                float(eye),
                0.3 * np.sum(friends & close),
                0.3 * np.sum(rivals & close),
                0.1 * np.sum(friends & near),
                0.1 * np.sum(rivals & near),
                0.7 * np.exp(-last[0] / 8),
                0.4 * np.exp(-last[1] / 8),
                0.24 * np.exp(-last[2:] / 12).sum(),
                -0.007 * DIST[a, recent].mean(),
            ],
            dtype=float,
        )

    delta = at(pair[1]) - at(pair[0])
    return delta / max(float(np.linalg.norm(delta)), 1.0e-12)


def rule(x: np.ndarray) -> float:
    """A hand-written geometric prior with no access to engine labels."""
    return float(
        x
        @ [-0.8, -0.2, 0.5, 0.5, 1.5, -1.0, 0.4, -1.0, -0.15, 0.15, -0.12, 0.12, 0.5, 0.15, 0.12, 0.2]
    )


class Readout:
    """A shared recursive least squares preconditioner with at most three protected features."""

    def __init__(self):
        self.w = np.zeros(WIDTH)
        self.p = np.eye(WIDTH) / PRIOR
        self.seen = self.bought = 0
        self.skipped = False
        self.examples = []
        self.q = np.empty((0, WIDTH))
        self.anchors = np.empty((0, WIDTH))
        self.values = None
        self.frozen = False

    def protect(self) -> None:
        """Protect high signed margins, with independent rows chosen greedily."""
        self.frozen = True
        ranked = [(float(x @ self.w) * y, x) for x, y in self.examples]
        for margin, x in sorted(ranked, key=lambda t: -t[0]):
            if margin <= 0.1 or len(self.q) >= 3:
                break
            r = x - (x @ self.q.T) @ self.q
            norm = np.linalg.norm(r)
            if norm > 1.0e-8:
                self.q = np.vstack((self.q, r / norm))
                self.anchors = np.vstack((self.anchors, x))
        self.values = self.anchors @ self.w
        self.examples.clear()

    def update(self, x: np.ndarray, y: int, guarded: bool) -> tuple:
        """Take a preconditioned step projected off the cached anchor span."""
        v = self.p @ x
        den = 1.0 + x @ v
        raw = v * ((y - x @ self.w) / den)
        self.p -= np.outer(v, v) / den
        step = raw - (raw @ self.q.T) @ self.q if guarded else raw
        self.w += step
        self.bought += 1
        if guarded and not self.frozen:
            self.examples.append((x.copy(), y))
        drift = (
            float(max(abs(self.anchors @ self.w - self.values), default=0.0)) if self.frozen else 0.0
        )
        require(drift < 1.0e-11, 'protected response drift')
        return float(np.linalg.norm(raw)), float(np.linalg.norm(step)), drift


class Student:
    """The only supervision is correctness of this student's own purchased binary move."""

    def __init__(self, mode: str):
        require(mode in ARMS + SHADOW, 'mode')
        self.mode = mode
        self.shared = mode not in ('local', 'matched')
        self.heads = [Readout() for _ in range(2 if self.shared else 4)]
        self.codes = set()
        self.pending = None
        self.fee = 0

    def head(self, code: int) -> Readout:
        return self.heads[code // 2 if self.shared else code]

    def offer(
        self, code: int, x: np.ndarray, review: bool = False, same: bool | None = None
    ) -> tuple:
        """Commit a binary move and purchase before receiving a teacher verdict."""
        require(self.pending is None and code in range(4) and x.shape == (WIDTH,), 'commitment')
        require((self.mode in ('matched', 'unprotected')) == (type(same) is bool), 'shadow')
        h = self.head(code)
        if (
            not review
            and self.mode == 'active'
            and code not in self.codes
            and (code ^ 1) in self.codes
        ):
            h.protect()
        if not review:
            self.codes.add(code)
        sign = 1 - 2 * (code % 2)
        value = float(h.w @ x) if self.mode != 'fixed' else rule(x)
        move = int(sign * value > 0.0)
        uncertainty = float(x @ h.p @ x)
        buy = True
        if self.mode == 'active':
            buy = h.bought < 5 or h.skipped or abs(value) < 0.45 * np.sqrt(uncertainty)
        elif self.mode == 'periodic':
            buy = h.seen < 5 or (h.seen % 3) != 2
        elif self.mode == 'fixed':
            buy = False
        elif same is not None:
            buy = same
        buy = bool(buy and not review)
        self.pending = h, x.copy(), move, sign, buy
        if not review:
            h.seen += 1
            h.skipped = not buy
        return move, buy, sign * value, uncertainty

    def settle(self, ok: bool | None) -> tuple:
        """Consume one paid correctness bit or a missing value if skipped."""
        require(self.pending is not None, 'no prior action')
        h, x, move, sign, buy = self.pending
        require((buy and type(ok) is bool) or (not buy and ok is None), 'incorrect billing')
        self.pending = None
        if not buy:
            return 0.0, 0.0, 0.0
        y = sign * (2 * (move ^ int(not ok)) - 1)
        self.fee += 1
        return h.update(x, y, self.mode == 'active')
