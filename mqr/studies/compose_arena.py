"""E7 evaluator-side Go histories and selectively paid binary feedback.

The student receives observations and masked signed targets, never a Turn, a
grading rule, or the evaluator's offline oracle. Reuse the E6 layout generator.
"""
from __future__ import annotations

import numpy as np

from mqr.go import BLACK, WHITE, GoBoard
from mqr.studies.bridge_board import CANDIDATES, labels
from mqr.studies.relay_arena import Arena, Episode, panel

__all__ = ["Arena", "Episode", "Turn", "answers", "panel"]
_BATCH = 16


def _rules(rule: int | np.ndarray, size: int) -> np.ndarray:
    r = np.asarray(rule)
    if r.shape not in ((), (size,)) or r.dtype.kind not in "iu":
        raise ValueError("Expected one integer rule or one rule per row")
    if np.any((r < 0) | (r >= 20)):
        raise ValueError("Rule must be in [0, 19]")
    return np.broadcast_to(r, (size,)).astype(np.int64)


def answers(moves: np.ndarray, rule: int | np.ndarray) -> np.ndarray:
    """Offline oracle for integer histories [B,T>=4]. Return signed int64 [B].

    Only the first four placements matter. Rules 0..11 match E6. Rules 12..19
    pair (Black upper, White right) or (Black right, White upper), alternating
    within the four operations equal, unequal, AND and OR.
    """
    rows = np.asarray(moves)
    if rows.ndim != 2 or rows.shape[1] < 4 or rows.dtype.kind not in "iu":
        raise ValueError("Expected integer histories with at least four placements")
    prefix = rows[:, :4]
    if np.any((prefix < 0) | (prefix >= 100)):
        raise ValueError("Invalid 10x10 prefix")
    r = _rules(rule, len(prefix))
    y = np.empty(len(prefix), dtype=np.int64)
    old = r < 12
    if old.any():
        y[old] = labels(prefix[old], r[old])
    new = ~old
    if new.any():
        black, white = prefix[new, :2].T
        k = r[new]-12
        even = k % 2 == 0
        a = np.where(even, black >= 50, black % 10 >= 5)
        b = np.where(even, white % 10 >= 5, white >= 50)
        truth = np.choose(k // 2, (a == b, a != b, a & b, a | b))
        y[new] = 2*truth.astype(np.int64)-1
    return y


def _choices(signs: np.ndarray) -> np.ndarray:
    s = np.asarray(signs)
    if s.shape != (_BATCH,) or s.dtype.kind not in "iuf" or not np.isin(s, (-1, 1)).all():
        raise ValueError("Expected 16 signed actions")
    return s.astype(np.int64)


def _mask(mask: np.ndarray) -> np.ndarray:
    selected = np.asarray(mask)
    if selected.shape != (_BATCH,) or selected.dtype.kind != "b":
        raise ValueError("Expected a Boolean mask of length 16")
    return selected.copy()


def _paid_targets(moves: np.ndarray, played: np.ndarray, rules: np.ndarray,
                  selected: np.ndarray) -> np.ndarray:
    """Reconstruct labels from the outcomes of only the purchased actions."""
    out = np.zeros(_BATCH, dtype=np.int64)
    if selected.any():
        action = played[selected]
        correct = action == answers(moves[selected], rules[selected])
        out[selected] = np.where(correct, action, -action)
    return out


class Turn:
    """One E6 batch, with a single settlement after one or two black decisions."""

    def __init__(self, ep: Episode):
        rows = np.asarray(ep.moves)
        if (rows.ndim != 2 or rows.shape[0] != _BATCH or rows.shape[1] < 4
                or rows.shape[1] % 2 or rows.dtype.kind not in "iu"
                or len(ep.boards) != _BATCH):
            raise ValueError("Expected an E6 batch of 16 even-length histories")
        self._episode = ep
        self._moves = rows.copy()
        self._games: list[GoBoard] = []
        self._options: np.ndarray | None = None
        self._stage = "initial"
        self._paid = 0

    @property
    def paid(self) -> int:
        """Number of paid action outcomes, counting both decisions separately."""
        return self._paid

    @property
    def complete(self) -> int:
        """Number of actual terminal boards. A single-action drill ends at zero."""
        return sum(b.game_over for b in self._games)

    def _require(self, stage: str) -> None:
        if self._stage != stage:
            raise RuntimeError(f"Expected {stage}, found {self._stage}")

    def play(self, signs: np.ndarray) -> None:
        """Commit 16 first decisions on board clones, without grading."""
        self._require("initial")
        s = _choices(signs)
        games = self._episode.commit(s)
        if len(games) != _BATCH:
            raise RuntimeError("Incomplete first commitments")
        for b, history, choice in zip(games, self._moves.tolist(), s):
            if (b.size != 10 or b.game_over or b.to_play != WHITE
                    or b.move_history != history + [CANDIDATES[int(choice < 0)]]):
                raise RuntimeError("First move differs from the teaching history or choice")
        self._games = games
        self._stage = "played"

    def reply(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the White branch [16] and actual new Black/White points [16,2]."""
        self._require("played")
        games = [b.copy() for b in self._games]
        branch, options = self._episode.continue_game(games)
        added = np.array([b.move_history[-2:] for b in games], dtype=np.int64)
        rows, columns = np.divmod(added, 10)
        distance = np.abs(rows[:, 0]-rows[:, 1]) + np.abs(columns[:, 0]-columns[:, 1])
        if (options.shape != (_BATCH, 2) or not np.array_equal(branch, added[:, 1] >= 50)
                or not np.array_equal(branch, added[:, 0] == CANDIDATES[1])
                or not np.all(distance == 1)
                or np.any(options[:, 0] == options[:, 1])):
            raise RuntimeError("Reply or action menu mismatch")
        for b, pair in zip(games, options):
            if (len(b.move_history) != self._moves.shape[1]+2 or b.to_play != BLACK
                    or not all(b.is_legal(int(point)) for point in pair)):
                raise RuntimeError("Expected two legal Black actions after White's reply")
        self._games = games
        self._options = options.copy()
        self._stage = "replied"
        return branch.copy(), added

    def finish(self, signs: np.ndarray) -> None:
        """Play each second action and two passes. No answers are computed."""
        self._require("replied")
        s = _choices(signs)
        games = [b.copy() for b in self._games]
        # E6 Episode.finish grades the whole batch. Keep play separate from grading.
        for b, pair, choice in zip(games, self._options, s):
            point = int(pair[int(choice < 0)])
            move = b.play(point)
            if move.player != BLACK or move.action != point:
                raise RuntimeError("Second move differs from the committed choice")
            b.play(b.pass_action)
            b.play(b.pass_action)
            if not b.game_over or b.move_history[-3] != point:
                raise RuntimeError("Expected the committed move and a two-pass ending")
        self._games = games
        self._stage = "finished"

    def feedback(self, rule: int | np.ndarray, mask: np.ndarray,
                 follow_rules: int | np.ndarray | None = None,
                 follow_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Settle once, returning two signed [16] arrays with zero for every unpaid row."""
        if self._stage not in ("played", "finished"):
            raise RuntimeError("Commit all requested actions before a single settlement")
        double = self._stage == "finished"
        if double != (follow_rules is not None) or double != (follow_mask is not None):
            raise ValueError("Provide follow-up rules and mask only for two-action turns")
        primary = _rules(rule, _BATCH)
        buy = _mask(mask)
        if double:
            secondary = _rules(follow_rules, _BATCH)
            buy_second = _mask(follow_mask)
        # The rewards are tied to the actual actions, never to mutable caller arrays.
        idx = self._moves.shape[1]
        played = np.array([b.move_history[idx] for b in self._games], dtype=np.int64)
        if not np.isin(played, CANDIDATES).all():
            raise RuntimeError("First action outside the legal menu")
        first = np.where(played == CANDIDATES[0], 1, -1)
        if double:
            played = np.array([b.move_history[idx+2] for b in self._games], dtype=np.int64)
            if not (played[:, None] == self._options).any(axis=1).all():
                raise RuntimeError("Second action outside the legal menu")
            second = np.where(played == self._options[:, 0], 1, -1)
        a = _paid_targets(self._moves, first, primary, buy)
        b = (_paid_targets(self._moves, second, secondary, buy_second) if double
             else np.zeros(_BATCH, dtype=np.int64))
        self._paid = int(buy.sum()) + (int(buy_second.sum()) if double else 0)
        self._stage = "settled"
        return a, b
