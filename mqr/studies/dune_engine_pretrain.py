"""E28b. Fit signed ranking residuals to paid ternary receipts; preserve selected old responses."""

from __future__ import annotations

import numpy as np

from mqr.studies.dune_engine import EXPERTS, require, signs

KINDS = ('warm', 'cold', 'unprotected', 'frozen', 'fixed', 'tactical')
RIDGE = 14.0
D = len(EXPERTS)


def receipts(streams: dict) -> tuple:
    """Consume only the shared student's purchased observations. No teacher metadata."""
    rows = [[], []]
    count = 0
    for seed in sorted(streams):
        stream = streams[seed]
        for g in stream['games']['shared']:
            for e in g['events']:
                pick, buy, _ = e['proposals'][0]
                if not buy:
                    continue
                count += 1
                ok = e['correct'][0]
                if ok:
                    c = e['code']
                    y = (1 - 2 * (c % 2)) * (2 * pick - 1) * ok
                    rows[c // 2].append((signs(np.array(e['x'])), y))
    return rows, count


class Head:
    """Ridge in the null space of independent protected rows."""

    def __init__(self, examples: list, protect: bool):
        x = np.array([q for q, _ in examples]).reshape(-1, D)
        y = np.array([t for _, t in examples])
        h = RIDGE * np.eye(D) + x.T @ x
        self.w = np.linalg.solve(h, RIDGE * 0.35 * np.eye(D)[0] + x.T @ y)
        self.anchors = np.empty((0, D))
        if protect:
            margins = (x @ self.w) * y
            for j in np.argsort(-margins, kind='stable'):
                if len(self.anchors) == 3 or margins[j] <= 0.0:
                    break
                rows = np.vstack([self.anchors, x[j]])
                if np.linalg.matrix_rank(rows) == len(rows):
                    self.anchors = rows
        self.values = self.anchors @ self.w
        n = np.linalg.svd(self.anchors, full_matrices=True)[2][len(self.anchors) :].T
        self.p = n @ np.linalg.solve(n.T @ h @ n, n.T)
        self.n = self.buys = self.learned = 0
        self.drift = 0.0

    def train(self, x: np.ndarray, y: int) -> float:
        self.buys += 1
        if y == 0:
            return 0.0
        v = self.p @ x
        z = 1.0 + x @ v
        step = v * ((y - x @ self.w) / z)
        self.w += step
        self.p -= np.outer(v, v) / z
        self.learned += 1
        self.drift = max(self.drift, max(abs(self.anchors @ self.w - self.values), default=0.0))
        require(self.drift < 1.0e-10, 'anchor violation')
        return float(np.linalg.norm(step))


class Learner:
    def __init__(self, kind: str, records: list):
        require(kind in KINDS, 'kind')
        self.kind = kind
        self.arm = 'matched' if kind in ('cold', 'unprotected') else kind
        seed = records if kind in ('warm', 'unprotected', 'frozen') else [[], []]
        self.heads = [Head(items, kind == 'warm') for items in seed]
        self.pending = None

    def weights(self, code: int) -> np.ndarray:
        if self.kind == 'fixed':
            return np.eye(D)[0]
        if self.kind == 'tactical':
            return np.eye(D)[1 if code < 2 else 3]
        return self.heads[code // 2].w

    def offer(
        self, raw: np.ndarray, code: int, review: bool = False, matched: bool | None = None
    ) -> tuple:
        require(self.pending is None and (self.arm == 'matched') == (type(matched) is bool), 'bid')
        x = signs(raw)
        h = self.heads[code // 2]
        orient = 1 - 2 * (code % 2)
        v = float(self.weights(code) @ x) * orient
        buy = self.kind == 'warm' and (h.n < 6 or (h.n + 1) % 4 == 0 or abs(v) < 0.45)
        buy = bool((buy if matched is None else matched) and not review)
        self.pending = h, x, int(v > 0.0), buy, orient
        h.n += int(not review)
        return int(v > 0.0), buy, v

    def settle(self, outcome: int | None) -> float:
        require(self.pending is not None, 'no action')
        h, x, pick, buy, s = self.pending
        require(
            (buy and type(outcome) is int and outcome in (-1, 0, 1))
            or (not buy and outcome is None),
            'unpaid',
        )
        self.pending = None
        return h.train(x, s * (2 * pick - 1) * outcome) if buy else 0.0

    def fee(self) -> int:
        return sum(h.buys for h in self.heads)
