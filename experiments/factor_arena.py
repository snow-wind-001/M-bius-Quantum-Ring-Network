"""E8 evaluator. Play two decisions and sell only requested first-action outcomes."""
from __future__ import annotations

from numbers import Integral

import numpy as np

from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.compose_arena import Turn as _EpisodeTurn

__all__ = ["cells", "targets", "Turn"]


def _spec(spec: tuple) -> tuple[int, int, int]:
    if (not isinstance(spec, tuple) or len(spec) != 3
            or not all(isinstance(k, Integral) and not isinstance(k, bool) for k in spec)):
        raise ValueError("Expected two integer operand indices and a truth mask")
    i, j, code = map(int, spec)
    if not (0 <= i < 4 and 0 <= j < 4 and i != j and 0 <= code < 16):
        raise ValueError("Use distinct operands in 0..3 and a truth mask in 0..15")
    return i, j, code


def cells(moves: np.ndarray, spec: tuple) -> np.ndarray:
    """Return int64 [B] table indices from histories [B,T>=4], first operand high."""
    i, j, _ = _spec(spec)
    rows = np.asarray(moves)
    if (rows.ndim != 2 or rows.shape[1] < 4 or rows.dtype.kind not in "iu"
            or np.any((rows[:, :4] < 0) | (rows[:, :4] >= 100))):
        raise ValueError("Expected a valid four-placement prefix for each 10x10 history")
    black, white = rows[:, :2].T
    bits = (black >= 50, white >= 50, black % 10 >= 5, white % 10 >= 5)
    return 2*bits[i].astype(np.int64) + bits[j]


def targets(moves: np.ndarray, spec: tuple) -> np.ndarray:
    """Offline signed answers [B]. Bit zero corresponds to the two false operands."""
    idx = cells(moves, spec)
    return 2*((int(spec[2]) >> idx) & 1)-1


class Turn(_EpisodeTurn):
    """Identical E7 board transitions. Only the first action can receive feedback."""

    def feedback(self, spec: tuple, mask: np.ndarray) -> np.ndarray:
        """Settle once after both actions and two passes. Unpaid positions are zero."""
        self._require("finished")
        if self.complete != 16:
            raise RuntimeError("Expected sixteen completed games")
        task = _spec(spec)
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
