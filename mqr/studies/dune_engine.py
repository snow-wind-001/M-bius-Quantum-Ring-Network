"""E28. Paid ternary comparisons fit a mixture of residuals to a fixed geometric ranker."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mqr.studies.buoyant_engine import DIST, Delay, GoBoard, features, require, rule

ARMS = ('shared', 'local', 'fixed')
SHADOW = ('matched', 'all', 'same_fixed', 'tactical')
EXPERTS = ('base', 'attack', 'center', 'urgency', 'pressure', 'mix', 'edge', 'contact', 'last')
PRIOR = np.log(np.array([10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
RATE = 0.65
CENTER = (np.arange(100) % 10 - 4.5) ** 2 + (np.arange(100) // 10 - 4.5) ** 2


def public_scores(b: GoBoard, d: Delay, pair: list) -> np.ndarray:
    """Alternative public rankers. No examination of the teacher policy or other menus."""
    require(b.to_play == 1 and b.size == 10, 'black turn')
    base = rule(features(b, d, pair))
    board = np.array(b.board)
    heat = np.zeros(100)
    threats = np.zeros(100)
    covered = set()
    for i, c in enumerate(b.board):
        if not c or i in covered:
            continue
        group, libs = b._group_and_liberties(b.board, i)
        covered.update(group)
        if len(libs) <= 2:
            priority = (1.0 + np.log(len(group))) * (1.0 if len(libs) == 1 else 0.12)
            for p in libs:
                heat[p] += priority
                if c == 1:
                    threats[p] += priority
    recent = np.array(d.rows) - 1

    def rank(a: int) -> np.ndarray:
        _, capture, libs = b._simulate_stone(a)
        r, c = divmod(a, 10)
        edge = min(r, 9 - r, c, 9 - c)
        own = (DIST[a] <= 5) & (board == 1)
        enemy = (DIST[a] <= 5) & (board == -1)
        line = min(3, edge) * 0.62 - 0.6 * int(edge == 0)
        attack = (
            2.8 * np.log1p(capture)
            + 1.6 * threats[a]
            + min(libs, 4) * 0.18
            - 2.0 * int(libs <= 1)
            - 0.17 * own.sum()
            + 0.12 * enemy.sum()
            + line
        )
        center = -CENTER[a] / 20.0
        contact = np.exp(-DIST[a, recent[0]] / 8.0)
        pressure = -float(DIST[a] @ heat) / (25.0 * (heat.sum() + 0.1))
        urgency = pressure if heat.max() >= 1.0 else center + 0.15 * contact
        return np.array(
            [
                attack,
                center,
                urgency,
                center * 0.6 + pressure,
                0.8 * attack + 0.8 * urgency + 0.3 * contact,
                line - 0.2 * own.sum(),
                attack + 1.8 * contact,
                contact,
            ]
        )

    return np.r_[base, rank(pair[1]) - rank(pair[0])]


def signs(raw: np.ndarray) -> np.ndarray:
    """Ties in alternative heuristics defer to the base ranker."""
    return np.where(np.where(raw == 0, raw[0], raw) > 0, 1.0, -1.0)


@dataclass
class Ranker:
    logw: np.ndarray = field(default_factory=lambda: PRIOR.copy())
    n: int = 0
    buys: int = 0
    learned: int = 0

    def weights(self) -> np.ndarray:
        z = np.exp(self.logw - self.logw.max())
        return z / z.sum()

    def train(self, raw: np.ndarray, y: int) -> float:
        """Charge ties too, but they give no evidence of strict order."""
        self.buys += 1
        if y == 0:
            return 0.0
        self.learned += 1
        before = self.weights()
        self.logw -= RATE * (signs(raw) != y)
        return float(np.linalg.norm(self.weights() - before))


class Student:
    def __init__(self, arm: str):
        require(arm in ARMS + SHADOW, 'arm')
        self.arm = arm
        self.shared = arm not in ('local', 'matched')
        self.heads = [Ranker() for _ in range(2 if self.shared else 4)]
        self.pending = None

    def head(self, code: int) -> Ranker:
        return self.heads[code // 2 if self.shared else code]

    def weights(self, code: int) -> np.ndarray:
        if self.arm in ('fixed', 'same_fixed'):
            return np.eye(len(EXPERTS))[0]
        if self.arm == 'tactical':
            return np.eye(len(EXPERTS))[1 if code < 2 else 3]
        return self.head(code).weights()

    def offer(
        self, raw: np.ndarray, code: int, review: bool = False, matched: bool | None = None
    ) -> tuple:
        require(self.pending is None and code in range(4), 'outstanding')
        require((self.arm == 'matched') == (type(matched) is bool), 'paired purchase')
        h = self.head(code)
        v = float(self.weights(code) @ signs(raw))
        sign = 1 - 2 * (code % 2)
        pick = int(sign * v > 0.0)
        buy = h.n < 6 or (h.n + 1) % 4 == 0 or abs(v) < 0.70
        if self.arm == 'all':
            buy = True
        if self.arm in ('fixed', 'same_fixed', 'tactical'):
            buy = False
        if matched is not None:
            buy = matched
        buy = bool(buy and not review)
        self.pending = h, raw.copy(), pick, buy, sign
        if not review:
            h.n += 1
        return pick, buy, sign * v

    def settle(self, outcome: int | None) -> float:
        """Only +1 correct, -1 wrong, 0 indistinguishable, None if not purchased."""
        require(self.pending is not None, 'no question')
        h, x, pick, buy, sign = self.pending
        require(
            (buy and type(outcome) is int and outcome in (-1, 0, 1))
            or (not buy and outcome is None),
            'incorrect settlement',
        )
        self.pending = None
        if not buy:
            return 0.0
        return h.train(x, sign * (2 * pick - 1) * outcome)

    def fee(self) -> int:
        return sum(h.buys for h in self.heads)
