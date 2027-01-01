"""Selective feedback for unfamiliar names of previously learned behaviors."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.compose_student import Student, design, separating_rows, sign, snapshot_query
from mqr.studies.relay_student import Query


@dataclass(frozen=True)
class Proposal:
    """Pre-feedback votes. A round is settled once and only against these votes."""
    query: Query
    choice: np.ndarray
    votes: np.ndarray
    mask: np.ndarray


class Teaching:
    """An auxiliary full-window binding request, without any task or class identifier."""

    def __init__(self, student: Student):
        self.student = student
        self.pending: Proposal | None = None

    def propose(self, state: np.ndarray, query: Query, budget: int = 8,
                *, shuffle: bool = False) -> Proposal:
        """Choose labels for one 16-action window according to prior disagreements."""
        s = self.student
        if (self.pending is not None or s.work is not None or len(s.rules) < 2
                or state.shape != (16, 2, s.width) or not np.isfinite(state).all()
                or not isinstance(budget, (int, np.integer)) or budget not in (8, 16)):
            raise ValueError('Invalid or unfinished teaching batch')
        query = snapshot_query(query, s.keys)
        x = design(state)
        votes = sign(query.bias+s.outputs(x))
        k, _ = s.retrieve(query)
        preferred = np.array([], dtype=int) if shuffle else separating_rows(votes)
        order = s.rng.permutation(16)
        chosen = np.r_[preferred, order[~np.isin(order, preferred)]][:budget]
        mask = np.isin(np.arange(16), chosen)
        self.pending = Proposal(query, votes[:, k].copy(), votes, mask)
        public = Proposal(snapshot_query(query, s.keys), self.pending.choice.copy(),
                          votes.copy(), mask.copy())
        for a in (public.choice, public.votes, public.mask):
            a.flags.writeable = False
        return public

    def settle(self, targets: np.ndarray) -> dict:
        """Only paid signed responses may affect eligibility and binding."""
        item, s = self.pending, self.student
        if (item is None or targets.shape != (16,) or not np.isin(targets, [-1, 0, 1]).all()
                or not np.array_equal(targets != 0, item.mask)):
            raise ValueError('Missing commitment or invalid evidence')
        self.pending = None
        truth = targets[item.mask]
        s.follow_paid += len(truth)
        count = np.sum(item.votes[item.mask] == truth[:, None], axis=0)
        first = int(count.argmax())
        second = int(np.partition(count, -2)[-2])
        slot, exact = s.retrieve(item.query)
        status = 'insufficient'
        if count[first] >= .875*len(truth) and count[first]-second >= 2:
            if exact:
                status = 'confirmed' if first == slot else 'conflict'
            elif len(s.keys) >= s.limit*5:
                status = 'capacity'
            else:
                s._bind(item.query, first)
                try:
                    if s.check() < -1e-8:
                        raise ArithmeticError('Previous behavior changed')
                except Exception:
                    s.keys.pop()
                    s.binding.pop()
                    s.memo.clear()
                    raise
                status = 'bound'
        return dict(status=status, before=slot, candidate=first, votes=count.tolist(),
                    paid=len(truth), correct=int(np.sum(item.choice[item.mask] == truth)))
