"""Budget and deployment tests for renewed verification after contradictions."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

from mqr.studies.compose_checkpoint import dump
from mqr.studies.compose_coach import resume
from mqr.studies.compose_portable import Reserve
from test_compose_student import BITS, QUERIES, SAME, STATES, trained, window


class ReserveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.version = 'test-reserve'
        self.model = resume(dump(trained(), self.version), self.version, review_conflicts=True)
        self.assertIsInstance(self.model, Reserve)
        self.model.begin()
        # First verify the same operation on a different input pair.
        for _ in range(4):
            window(self.model, QUERIES[6], BITS[:, 2]*BITS[:, 3])
        self.assertEqual('table', self.model.publish()['operation'])
        self.assertIn(9, self.model.verified)
        self.model.begin()
        window(self.model, QUERIES[5], SAME)

    def test_only_conflicts_require_renewed_verification(self) -> None:
        m = self.model
        self.assertLess(m.request(STATES).sum(), 16)
        for cause in ('tie', 'errors', 'revision', 'failed'):
            trial = deepcopy(m)
            w = trial.work
            if cause == 'tie':
                w['errors'][:] = 0
            elif cause == 'errors':
                w['errors'] += 1
            elif cause == 'revision':
                w['changes'] += 1
            else:
                w['history'][-1].update(program=(0, 1, 9), correct=0)
            before = trial.paid
            self.assertTrue(trial.request(STATES).all(), cause)
            self.assertEqual(trial.paid, before)

    def test_wrong_verification_restores_the_next_window_only_after_settlement(self) -> None:
        m = self.model
        mask = m.request(STATES)
        y = np.where(mask, SAME, 0)
        y[np.flatnonzero(mask)[0]] *= -1
        before = m.paid
        m.observe(STATES, QUERIES[5], y, m.predict(STATES, QUERIES[5]))
        self.assertEqual(m.paid-before, mask.sum())
        self.assertTrue(m.request(STATES).all())
        window(m, QUERIES[5], SAME)
        self.assertEqual(m.paid-before, mask.sum()+16)
        self.assertEqual('table', m.publish()['operation'])
        loaded = resume(dump(m, self.version), self.version, review_conflicts=True)
        self.assertGreaterEqual(loaded.check(), -1e-8)
        self.assertEqual(loaded.paid, m.paid)


if __name__ == '__main__':
    unittest.main()
