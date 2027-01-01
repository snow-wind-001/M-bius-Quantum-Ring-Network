"""Live 10x10 teaching episodes with delayed questions and action-dependent replies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.go import BLACK, GoBoard
from mqr.studies.bridge_board import CANDIDATES, Drill, labels
from mqr.studies.relay_student import phase_states

CUTOFFS = (0, 2, 4, 6, 8)


@dataclass
class Episode:
    """No answer is part of the observations or the candidate set."""

    moves: np.ndarray
    boards: list[GoBoard]
    states: dict[int, np.ndarray]

    def commit(self, actions: np.ndarray) -> list[GoBoard]:
        if actions.shape != (len(self.moves),) or not np.isin(actions, [-1, 1]).all():
            raise ValueError('One signed move per row')
        result = []
        for initial, choice in zip(self.boards, actions):
            board = initial.copy()
            move = board.play(CANDIDATES[int(choice < 0)])
            if move.player != BLACK or move.captures:
                raise RuntimeError('Illegal continuation')
            result.append(board)
        return result

    def grade(self, committed: list[GoBoard], q: int) -> np.ndarray:
        if len(committed) != len(self.moves):
            raise ValueError('Missing commitments')
        choices = []
        for b in committed:
            point = b.move_history[self.moves.shape[1]]
            choices.append(1 if CANDIDATES.index(point) == 0 else -1)
        return choices == labels(self.moves[:, :4], q)

    def continue_game(self, committed: list[GoBoard]) -> tuple[np.ndarray, np.ndarray]:
        """White replies near the played point. This selects the next question and actions."""
        points, branches = [], []
        for b in committed:
            chosen = b.move_history[-1]
            if chosen not in CANDIDATES:
                raise ValueError('Expected a committed action')
            ordered = sorted(range(100), key=lambda p: (abs(p//10-chosen//10)
                                                          + abs(p % 10-chosen % 10), p))
            reply = next(p for p in ordered if b.is_legal(p))
            b.play(reply)
            options = [p for p in ordered if b.is_legal(p)][:2]
            if len(options) != 2:
                raise RuntimeError('No pair of second actions')
            points.append(options)
            branches.append(int(reply >= 50))
        return np.asarray(branches), np.asarray(points)

    def finish(self, games: list[GoBoard], points: np.ndarray,
               choices: np.ndarray, rules: np.ndarray) -> np.ndarray:
        """Play the actual second response before grading. End by agreed passes."""
        played = []
        for b, pair, sign in zip(games, points, choices):
            move = b.play(int(pair[int(sign < 0)]))
            played.append(1 if move.action == pair[0] else -1)
            b.play(b.pass_action)
            b.play(b.pass_action)
            if not b.game_over:
                raise RuntimeError('Two passes did not finish the episode')
        return played == labels(self.moves[:, :4], rules)


class Arena:
    """Sample identical suffixes for the four orders of one layout, never using labels."""

    def __init__(self, seed: int, event: np.ndarray):
        self.source = Drill(seed)
        self.rng = np.random.default_rng([seed, 615])
        self.event = event

    def draw(self, delay: int) -> Episode:
        if delay < 0 or delay % 2:
            raise ValueError('Black must act next, so use an even number of extra stones')
        prefix = self.source.draw()
        histories = np.empty((len(prefix), 4+delay), dtype=int)
        histories[:, :4] = prefix
        groups = np.unique(np.sort(prefix, axis=1), axis=0, return_inverse=True)[1]
        boards = [GoBoard(10) for _ in prefix]
        for row, b in zip(prefix, boards):
            for p in row.tolist():
                b.play(p)
        for g in np.unique(groups):
            ids = np.flatnonzero(groups == g)
            ref = boards[ids[0]]
            for t in range(delay):
                for p in self.rng.permutation(100).tolist():
                    if any(abs(p//10-c//10)+abs(p % 10-c % 10) <= 2 for c in CANDIDATES):
                        continue
                    if not ref.is_legal(p):
                        continue
                    trial = ref.copy()
                    if trial.play(p).captures:
                        continue
                    if t % 2 and any(not trial.is_legal(c) or trial.copy().play(c).captures
                                     for c in CANDIDATES):
                        continue
                    break
                else:
                    raise RuntimeError('Could not extend a legal history')
                histories[ids, 4+t] = p
                for i in ids:
                    if boards[i].play(p).captures:
                        raise RuntimeError('Captured within a common suffix')
            if any(boards[i].position_key() != ref.position_key() for i in ids):
                raise RuntimeError('A quartet lost board equality')
        states = phase_states(self.event[np.arange(4+delay) % 2, histories], CUTOFFS)
        return Episode(histories, boards, states)


def panel(arena: Arena, delays: tuple[int, ...]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """New physical layouts. The test harness alone can compute labels from the prefix."""
    cases = [arena.draw(n) for n in delays]
    return (np.vstack([a.moves[:, :4] for a in cases]),
            {k: np.vstack([a.states[k] for a in cases]) for k in CUTOFFS})
