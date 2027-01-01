"""E36. Causal preference induction with expandable, protected six-write memories."""
from __future__ import annotations

from itertools import product
import math

import numpy as np

SCALE = np.array((2., 2., 1., 1., .5, 1.))
RATIOS = np.exp2(np.arange(-5, 6) / 2)
SIGNS = np.array(list(product((-1, 1), repeat=2)))
FORMS = len(RATIOS) + 2
WIDTH = FORMS * 4 * 6
NOISE = .015
UNIFORM = np.full(FORMS, 1. / FORMS)
COLUMNS = WIDTH + FORMS
MAX_ACTIVE = 6


def rotation() -> tuple[np.ndarray, np.ndarray]:
    """Q^6 = -I. The six impulse responses Q^j f are orthonormal."""
    q = np.zeros((6, 6))
    for j in range(0, 6, 2):
        a = (j + 1) * math.pi / 6
        q[j:j+2, j:j+2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    f = np.tile([1., 0.], 3) / math.sqrt(3)
    return q, np.stack([np.linalg.matrix_power(q, j) @ f for j in range(6)])


Q, BASIS = rotation()


def votes(delta: np.ndarray, axis: int) -> np.ndarray:
    """From [n,12] unwhitened differences to votes [n,13 forms,4 signs,6 lags]."""
    if delta.ndim != 2 or delta.shape[1] != 12 or not 0 <= axis < 6:
        raise ValueError('Raw position and history contrasts required')
    a = (delta[:, axis] * SCALE[axis])[:, None, None] * SIGNS[None, :, :1]
    b = delta[:, None, 6:] / 3 * SIGNS[None, :, 1:]
    # Use stable equality for raw distances and candidate contrasts obtained by subtraction.
    a = np.where(abs(a) < 1.e-10, 0., a)
    b = np.where(abs(b) < 1.e-10, 0., b)
    out = np.empty((len(delta), FORMS, 4, 6), bool)
    out[:, 0] = np.where(a != 0, a, b) > 0
    out[:, -1] = np.where(b != 0, b, a) > 0
    out[:, 1:-1] = (a[:, None] + RATIOS[None, :, None, None] * b[:, None]) > 1.e-10
    return out


def normalize(x: np.ndarray) -> np.ndarray:
    return x / x.sum()


def prior(evidence: np.ndarray) -> np.ndarray:
    """One common form per route with a uniform restart component."""
    return .93 * normalize(np.exp(evidence - evidence.max())) + .07 * UNIFORM


class Lane:
    """No overwrite. Frozen blocks sleep until queried. Last block has at most six writes."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.blocks = []
        self.n = 0
        self.gain = 0.

    @property
    def nbytes(self) -> int:
        return sum(x.nbytes for x in self.blocks) + 8

    def write(self, packet: np.ndarray) -> int:
        """New [325] row. All previous decoded rows are invariant in exact arithmetic."""
        if packet.shape != (COLUMNS,) or not np.isfinite(packet).all():
            raise ValueError('Invalid packet')
        j = self.n % MAX_ACTIVE
        if j == 0:
            self.blocks.append(np.zeros((MAX_ACTIVE, COLUMNS)))
        if self.direct:
            self.blocks[-1][j] = packet
        else:
            self.blocks[-1] = Q @ self.blocks[-1] + np.outer(BASIS[0], packet)
        self.n += 1
        return self.n - 1

    def read(self, j: int) -> np.ndarray:
        if not 0 <= j < self.n:
            raise IndexError(j)
        block, pos = divmod(j, MAX_ACTIVE)
        if self.direct:
            return self.blocks[block][pos].copy()
        age = min(self.n, MAX_ACTIVE * (block + 1)) - 1 - j
        return BASIS[age] @ self.blocks[block]

    def scores(self) -> np.ndarray:
        # Read the marginal evidence only. Never reconstruct a teacher answer from a test.
        return sum((np.round(self.read(j)[-FORMS:], 9) for j in range(self.n)), np.zeros(FORMS))


class Lesson:
    """Evidence conditional on the form, without passing old signs or positions to a new lesson."""

    def __init__(self, axis: int, lag: int, source: np.ndarray, active: bool):
        if not 0 <= axis < 6 or not 0 <= lag < 6:
            raise ValueError('Language channel outside the six-way instrument')
        self.axis = axis
        self.source = source.copy()
        self.active = active
        self.pi = self.source if active else UNIFORM
        addr = np.full(6, .008)
        addr[lag] = .96
        self.conditional = np.broadcast_to(addr / 4, (FORMS, 4, 6)).copy()
        self.evidence = np.zeros(FORMS)
        self.pending = None
        self.n = 0
        self.w = self.weights()

    def weights(self) -> np.ndarray:
        mass = normalize(self.pi * np.exp(self.evidence - self.evidence.max()))
        return (mass[:, None, None] * self.conditional).ravel()

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = votes(x, self.axis).reshape(len(x), WIDTH)
        return np.round(h @ self.w, 10)

    def propose(self, actual: np.ndarray) -> tuple[bool, bool]:
        """Commit a move and a fee request before viewing a teacher label."""
        if self.pending is not None:
            raise ValueError('Awaiting the previous verdict')
        p = self.predict(actual[None])[0]
        return bool(p > .5), bool(not self.n or min(p, 1 - p) >= .09)

    def select(self, panel: np.ndarray) -> int:
        return int(np.argmin(np.round(abs(self.predict(panel) - .5), 10)))

    def request(self, x: np.ndarray) -> None:
        if self.pending is not None or x.shape != (12,):
            raise ValueError('Require a single question')
        self.pending = votes(x[None], self.axis)[0]

    def settle(self, label: bool | None) -> float:
        """Only a paid, binary teacher answer changes the belief."""
        if self.pending is None or (label is not None and type(label) is not bool):
            raise ValueError('Require an outstanding binary verdict')
        h, self.pending = self.pending, None
        if label is None:
            return 0.
        self.conditional *= np.where(h == label, 1. - NOISE, NOISE)
        z = self.conditional.sum(axis=(1, 2))
        self.evidence += np.log(z)
        self.conditional /= z[:, None, None]
        self.n += 1
        old, self.w = self.w, self.weights()
        return float(np.linalg.norm(self.w - old))

    def score(self) -> float:
        p = np.exp(self.evidence - self.evidence.max())
        return math.log(float((p @ self.source) / (p @ UNIFORM)))

    def packet(self) -> np.ndarray:
        return np.r_[self.w, self.evidence]


class Student:
    """One lifelong student. The route is determined by Qwen's predicted board channel."""

    def __init__(self, mode: str = 'bank', direct: bool = False):
        if mode not in ('fresh', 'bank', 'pool', 'always'):
            raise ValueError(mode)
        self.mode = mode
        self.direct = direct
        self.lanes = {}
        self.index = {}
        self.current = None

    @property
    def nbytes(self) -> int:
        return sum(lane.nbytes for lane in self.lanes.values())

    def begin(self, key: tuple, axis: int, lag: int) -> Lesson:
        if self.current is not None or key in self.index:
            raise ValueError('Seal the current lesson and use a new text key')
        route = 0 if self.mode == 'pool' else axis
        lane = self.lanes.get(route)
        use = bool(lane and self.mode != 'fresh')
        ready = use and (self.mode == 'always' or lane.gain > math.log(1.35))
        source = prior(lane.scores()) if use else UNIFORM
        lesson = Lesson(axis, lag, source, ready)
        self.current = (key, route, lesson)
        return lesson

    def seal(self) -> None:
        if self.current is None:
            raise ValueError('No lesson')
        key, route, lesson = self.current
        if lesson.pending is not None:
            raise ValueError('Unsettled verdict')
        if lesson.n:
            lane = self.lanes.setdefault(route, Lane(self.direct))
            j = lane.write(lesson.packet())
            self.index[key] = (route, j, lesson.axis)
            lane.gain += lesson.score()
        self.current = None

    def recall(self, key: tuple) -> np.ndarray:
        route, j, _ = self.index[key]
        return self.lanes[route].read(j)[:WIDTH]

    def judge(self, key: tuple, delta: np.ndarray) -> np.ndarray:
        h = votes(delta, self.index[key][2]).reshape(len(delta), WIDTH)
        return np.round(h @ self.recall(key), 10) > .5
