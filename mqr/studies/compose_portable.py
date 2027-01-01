"""E7. Access to learned decisions is separate from the head that predicted them."""
from __future__ import annotations

import numpy as np

from mqr.studies.compose_student import Rule, Student
from mqr.studies.relay_student import Query


class Portable(Student):
    """Expose reliable two-way heads as inputs to future composition."""

    def publish(self) -> dict:
        if self.work is None:
            raise RuntimeError('No current lesson')
        n, correct = self.work['tried'], self.work['hits'][1]
        receipt = super().publish()
        if (receipt['operation'] == 'dense' and n >= 16
                and correct >= .85*n and len(self.atoms) < 6):
            self.atoms.append(len(self.rules)-1)
            receipt.update(portable_dense=True, dense_pre_hits=correct, dense_pre_trials=n)
        return receipt


class Compact(Student):
    """Prefer a reliable linear head when prequential risks are close."""

    def observe(self, states: dict, q: Query, y: np.ndarray, action: np.ndarray) -> None:
        super().observe(states, q, y, action)
        w = self.work
        a, b = w['hits']
        n = w['tried']
        if (w['shadow'].kind == 'dense' and n >= 16 and a >= .85*n and b-a <= .05*n):
            row = w['history'][-1]
            w['changes'] += int(row['old'] == 'dense')-int(row['old'] == 'linear')
            row['next'] = 'linear'
            w['shadow'] = Rule('linear')


class Reserve(Portable):
    """Restore full verification in the next window if previous support was fragile."""

    def request(self, states: dict) -> np.ndarray:
        w = self.work
        candidate = w['shadow']
        if candidate and candidate.program is not None:
            errors = w['errors']
            if (errors.min() > 0 or np.sum(errors == errors.min()) > 1 or w['changes']
                    or any(r['program'] and r['correct'] < r['n'] for r in w['history'])):
                return np.ones(16, dtype=bool)
        return super().request(states)
