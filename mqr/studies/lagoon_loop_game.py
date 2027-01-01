"""Action-conditioned ternary register, compositional route and online orientation inference."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np

PERMS = np.array(list(permutations(range(3))))
HISTORIES = np.array(list(product(range(3), repeat=4)))


def center(x: np.ndarray) -> np.ndarray:
    """All logits are equivalent up to adding a constant across output labels."""
    return x - x.mean(-1, keepdims=True)


def rank_one(values: np.ndarray) -> np.ndarray:
    """Best rank-one approximation to each row-centered, history-dependent score matrix."""
    u, s, v = np.linalg.svd(values, full_matrices=False)
    return (u[..., :1] * s[..., None, :1]) @ v[..., :1, :]


def route(choice: np.ndarray, x: np.ndarray, cut: bool = False) -> tuple[int, int]:
    """Two [3,3] logit maps. A single three-way selector is carried to the second request."""
    selector = 0 if cut else int(choice[0, x[3]].argmax())
    return selector, int(choice[1, x[selector]].argmax())


class Ring:
    """Four one-hot turns. A cyclic permutation transports old cells before the oldest is overwritten."""

    def __init__(self):
        self.state = np.zeros((4, 3), dtype=np.uint8)

    def push(self, zone: int) -> None:
        if zone not in range(3):
            raise ValueError('Unknown zone')
        self.state = np.roll(self.state, -1, axis=0)
        self.state[-1] = np.arange(3) == zone

    def read(self) -> np.ndarray:
        if not self.state.any(1).all():
            raise RuntimeError('Insufficient observations')
        return self.state.argmax(1)


class Student:
    """No true topics, judge permutation or uncommitted correction enters the posterior."""

    def __init__(self, learning: bool = True):
        self.learning = learning
        self.p = np.full(6, 1 / 6)
        self.pending = None
        self.paid = 0

    def decisions(self) -> np.ndarray:
        """Marginal MAP under each predicted latent action. Equal masses break left."""
        if not self.learning or self.paid == 0:
            return np.arange(3)
        vote = np.einsum('n,nij->ij', self.p, np.eye(3)[PERMS])
        return vote.round(12).argmax(-1)

    def propose(self, guess: int) -> int:
        if self.pending is not None or guess not in range(3):
            raise ValueError('Invalid or unsettled proposal')
        if self.paid == 0:
            action = int(guess)
        else:
            action = int(self.decisions()[guess])
        self.pending = guess, action
        return action

    def settle(self, verdict: bool) -> None:
        if self.pending is None or type(verdict) is not bool:
            raise ValueError('One Boolean per committed action')
        guess, action = self.pending
        likelihood = np.where(PERMS[:, guess] == action, 0.6, 0.2)
        if self.learning:
            self.p *= likelihood if verdict else 1.0 - likelihood
            self.p /= self.p.sum()
        self.paid += 1
        self.pending = None
