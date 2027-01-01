"""E9 evaluator. Hidden matchings, balanced tasks and paid Go feedback."""
from __future__ import annotations

from itertools import combinations
from numbers import Integral

import numpy as np

from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.compose_arena import Turn as _EpisodeTurn
from mqr.studies.relay_arena import Arena, Episode, panel

__all__ = ["Arena", "Episode", "panel", "cells", "targets", "Turn", "syllabus", "shift"]


def cells(moves: np.ndarray) -> np.ndarray:
    """Map [B,T>=4] histories to int64 [B] indices in BU,WU,BR,WR bit order."""
    rows = np.asarray(moves)
    if (rows.ndim != 2 or rows.shape[1] < 4 or rows.dtype.kind not in "iu"
            or np.any((rows[:, :4] < 0) | (rows[:, :4] >= 100))):
        raise ValueError("Expected four leading 10x10 placements per history")
    black, white = rows[:, :2].T
    return (8 * (black >= 50).astype(np.int64) + 4 * (white >= 50)
            + 2 * (black % 10 >= 5) + (white % 10 >= 5))


def _signed(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isin(a, (-1, 1)).all():
        raise ValueError(f"Expected a signed +/-1 array of shape {shape}")
    return a.astype(np.int64, copy=False)


def targets(moves: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Return signed int64 [B] offline answers from a 16-cell truth table."""
    return _signed(table, (16,))[cells(moves)]


class Turn(_EpisodeTurn):
    """Reuse E7 physical transitions. Only the actual first decision is billable."""

    def feedback(self, table: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Settle once after the second action and two passes, zeroing unpaid rows."""
        self._require("finished")
        if self.complete != 16:
            raise RuntimeError("Expected sixteen completed games")
        task = _signed(table, (16,))
        buy = np.asarray(mask)
        if buy.shape != (16,) or buy.dtype.kind != "b":
            raise ValueError("Expected a Boolean purchase mask of length 16")
        selected = np.flatnonzero(buy)
        y = np.zeros(16, dtype=np.int64)
        if selected.size:
            n = self._moves.shape[1]
            played = np.asarray([self._games[k].move_history[:n+1] for k in selected])
            if (not np.array_equal(played[:, :n], self._moves[selected])
                    or not np.isin(played[:, n], CANDIDATES).all()):
                raise RuntimeError("History or actual first action did not match the drill")
            action = np.where(played[:, n] == CANDIDATES[0], 1, -1)
            ok = action == targets(played[:, :n], task)
            y[selected] = np.where(ok, action, -action)
        self._paid = len(selected)
        self._stage = "settled"
        return y


def _rng(seed: int, stream: int) -> np.random.Generator:
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    return np.random.default_rng([9000 + stream, int(seed)])


def _matching(rng: np.random.Generator, previous: np.ndarray | None = None) -> np.ndarray:
    """Uniform random permutation, rejecting the whole draw on a forbidden edge."""
    while True:
        pairs = rng.permutation(16).reshape(8, 2)
        left, right = pairs.T
        if np.isin(left ^ right, (1, 2, 4, 8)).any():
            continue
        # On 24 distinct balanced classes, different clusters cannot agree on
        # every task. Reject only a complete repeat of the old matching.
        if previous is not None and np.array_equal(previous[:, left], previous[:, right]):
            continue
        pairs.sort(axis=1)
        return pairs[pairs[:, 0].argsort()].astype(np.int64, copy=False)


def _classes(pairs: np.ndarray) -> np.ndarray:
    """Represent each class up to sign exactly once, with cell zero positive."""
    classes = np.full((35, 16), -1, dtype=np.int64)
    for row, more in zip(classes, combinations(range(1, 8), 3)):
        row[pairs[[0, *more]]] = 1
    return classes


def _draw(seed: int, stream: int, pool: np.ndarray, count: int) -> np.ndarray:
    indices = _rng(seed, stream).choice(len(pool), count, replace=False)
    signs = _rng(seed, stream + 1).choice((-1, 1), size=(count, 1))
    return pool[indices] * signs


def syllabus(seed: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return evaluator-only pairs [8,2], signed tasks [24,16] and 24 name IDs."""
    pairs = _matching(_rng(seed, 0))
    tables = _draw(seed, 1, _classes(pairs), 24)
    names = _rng(seed, 3).choice(32, 24, replace=False).tolist()
    return pairs, tables, names


def shift(seed: int, previous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Draw a changed matching and 8 new tasks excluding both signs of old tasks."""
    old = _signed(previous, (24, 16))
    canonical = old * old[:, :1]
    if np.any(old.sum(axis=1)) or len(np.unique(canonical, axis=0)) != 24:
        raise ValueError("Expected 24 distinct balanced tasks up to sign")
    pairs = _matching(_rng(seed, 4), old)
    pool = _classes(pairs)
    repeated = (pool[:, None, :] == canonical[None, :, :]).all(axis=2).any(axis=1)
    return pairs, _draw(seed, 5, pool[~repeated], 8)
