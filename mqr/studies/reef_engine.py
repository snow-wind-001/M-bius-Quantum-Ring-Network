"""Shared public Go salience from paid pair outcomes. The engine is never a feature."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.buoyant_engine import DIST, Delay, GoBoard, require

SQUARE = np.arange(100)
R, C = SQUARE // 10, SQUARE % 10
A, B = np.minimum(R, 9 - R), np.minimum(C, 9 - C)
EDGE = np.minimum(A, B)
LONG = np.maximum(A, B)
CENTER = ((R - 4.5)**2 + (C - 4.5)**2) / 40.5
CONTACT = (DIST == 1).astype(float)
SHELLS = np.array([DIST == k for k in (1, 2, 4, 5, 8, 9, 10)])
NEAR = np.exp(-DIST / 5.0)


@dataclass(frozen=True)
class Observation:
    """Legal-point features [L,D], pair difference [D] and proximity signs [L]."""
    x: np.ndarray
    delta: np.ndarray
    proximity: np.ndarray
    fallback: int


def view(b: GoBoard, delay: Delay, pair: list, history: bool = True) -> Observation:
    """Board before play. All distances are squared, groups are counted exactly once."""
    require(b.size == 10 and b.to_play == 1 and len(set(pair)) == 2 and
            len(pair) == 2 and len(delay.rows) == 8 and 1 <= min(delay.rows)
            and max(delay.rows) <= 100, 'observation')
    stones = np.asarray(b.board)
    filled = np.count_nonzero(stones) / 48.
    eye = np.zeros(100)
    vacancy = stones == 0
    liberties = np.zeros(100)
    captured = np.zeros(100)
    legal = np.zeros(100, bool)
    for p in np.flatnonzero(vacancy):
        try:
            board, cap, libs = b._simulate_stone(int(p))
        except ValueError:
            continue
        if (tuple(board), -b.to_play) in b.position_history:
            continue
        legal[p] = True
        liberties[p] = libs
        captured[p] = np.log1p(cap)
        eye[p] = all(b.board[n] == 1 for n in b._neighbors(int(p)))
    a, z = pair
    require(legal[a] and legal[z], 'pair is not playable')
    chains = np.zeros((2, 100, 4))
    covered = set()
    for point, stone in enumerate(b.board):
        if not stone or point in covered:
            continue
        group, libs = b._group_and_liberties(b.board, point)
        covered.update(group)
        if len(libs) <= 4:
            chains[int(stone < 0), list(libs), len(libs) - 1] += np.sqrt(len(group))
    own, enemy = chains
    h = np.array(delay.rows) - 1
    near = NEAR[:, h] if history else np.zeros((100, 8))
    danger = (liberties <= 1).astype(float)
    rescue = own[:, 0] * (liberties >= 2)
    siege = enemy[:, 1] * (liberties >= 2)
    parts = [
        *(1. * (EDGE == j) for j in range(4)),
        *(1. * (LONG == j) for j in range(1, 4)),
        CENTER, (EDGE == 2) * (LONG <= 3),
        danger, np.minimum(4., liberties) / 4., captured, eye,
        rescue, siege, (liberties == 2) * (captured == 0),
        (CONTACT @ vacancy) / 4., ((DIST == 2) @ vacancy) / 4.,
        (CONTACT @ (vacancy * (CONTACT @ vacancy))) / 12.,
        near[:, 0], near[:, 1], near[:, 2:4].mean(1), near[:, 4:].mean(1),
    ]
    for color, channel in ((1, own), (-1, enemy)):
        binary = (stones == color).astype(float)
        shell = SHELLS @ binary
        close = shell[0] + shell[1]
        parts.extend([*channel.T, *shell, (NEAR @ binary) / 4.,
                      (close > 0).astype(float), 1. * (close >= 3),
                      (CONTACT @ (binary * (CONTACT @ binary))) / 4.])
    parts.extend([(filled - .5) * v for v in parts[:20]])
    x = np.stack(parts, 1)
    return Observation(x[legal], x[z] - x[a], np.sign(DIST[a, legal] - DIST[z, legal]),
                       1 if z < a else -1)


def prior(dim: int) -> np.ndarray:
    """Public shape prior, meaningful even before any receipt."""
    w = np.zeros(dim)
    w[:23] = [-2.6, -1., .5, .3, -.6, 0., 0., .05, .8, -1.8, .4, 3., -3.,
              2., .45, -.4, .25, .2, .2, 1., .3, .2, .05]
    return w


def pack(obs: list) -> tuple:
    """Stack features with zero-vote padding. Padding never enters either side."""
    d = len(obs[0].delta)
    x = np.zeros((len(obs), 100, d))
    sign = np.zeros((len(obs), 100))
    for i, row in enumerate(obs):
        x[i, :len(row.x)] = row.x
        sign[i, :len(row.x)] = row.proximity
    return x, np.stack([row.delta for row in obs]), sign, np.array([row.fallback for row in obs])


def scores(w: np.ndarray, mat: tuple, which: int, temperature: float = 1.) -> np.ndarray:
    """Signed log odds for all examples, conditional on a strict comparison."""
    x, delta, sign, _ = mat
    if which == 0:
        return delta @ w
    logits = (x @ w) / temperature
    return np.logaddexp.reduce(np.where(sign > 0, logits, -np.inf), 1) - np.logaddexp.reduce(
        np.where(sign < 0, logits, -np.inf), 1)


def batch_grad(w: np.ndarray, mat: tuple, which: int, temperature: float = 1.) -> tuple:
    """[B] score, [B,D] exact Jacobian of non-tie log mass ratio."""
    x, delta, sign, _ = mat
    if which == 0:
        return delta @ w, delta
    logits = (x @ w) / temperature

    def zone(side: int):
        z = np.where(sign == side, logits, -np.inf)
        value = z.max(1)
        prob = np.exp(z - value[:, None])
        scale = prob.sum(1)
        return value + np.log(scale), prob / scale[:, None]
    first, high = zone(1)
    second, low = zone(-1)
    return first - second, ((high - low)[:, None, :] @ x)[:, 0, :] / temperature


def estimate(rows: list, which: int, ridge: float, rounds: int, temp: float,
             base: bool = True) -> tuple:
    """Damped Fisher scoring of the strict receipt likelihood under a Gaussian prior."""
    mat = pack([r for r, _ in rows])
    y = np.array([q for _, q in rows])
    w = prior(len(mat[1][0]))
    if not base:
        w *= 0.
    bg = w.copy()
    for i in range(rounds + 1):
        v, j = batch_grad(w, mat, which, temp)
        p = 1 / (1 + np.exp(-v.clip(-50., 50.)))
        h = ridge * np.eye(len(w)) + j.T @ (j * (p * (1 - p))[:, None])
        g = j.T @ (p - (y == 1)) + ridge * (w - bg)
        if i < rounds:
            w -= .6 * np.linalg.solve(h, g)
    return w, h, v, j

