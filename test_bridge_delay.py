"""Offline delay checks without Qwen weights."""
import unittest

import numpy as np

from experiments.bridge_delay import LAGS, distractors, extend
from experiments.bridge_online import symbolic
from mqr.studies.bridge_board import CANDIDATES, Drill, labels
from mqr.studies.bridge_student import Student


class DelayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.panel = Drill(5401).draw()
        cls.suffix = distractors(cls.panel, 5401)
        cls.student = Student(symbolic())

    def test_same_suffix_balanced_answers(self) -> None:
        self.assertFalse(np.isin(self.suffix, CANDIDATES).any())
        ids = np.unique(np.sort(self.panel, axis=1), axis=0, return_inverse=True)[1]
        for k in range(4):
            self.assertEqual(len(np.unique(self.suffix[ids == k], axis=0)), 1)
            for q in range(12):
                self.assertEqual(labels(self.panel[ids == k], q).sum(), 0)

    def test_period_four_and_superposition(self) -> None:
        clean = self.student.state(self.panel)
        for n in LAGS:
            tail = self.suffix[:, :n]
            gate = extend(self.student, self.panel, tail, "oracle_gate")
            full = extend(self.student, self.panel, tail, "full")
            blind = extend(self.student, self.panel, tail, "suffix")
            np.testing.assert_array_equal(gate, clean)
            np.testing.assert_allclose(full, clean + blind, atol=1e-14)
            np.testing.assert_array_equal(extend(self.student, self.panel, tail, "clear"), 0)

    def test_gate_rotates_instead_of_pausing(self) -> None:
        before = self.student.state(self.panel)
        after = extend(self.student, self.panel, self.suffix[:, :1], "oracle_gate")
        np.testing.assert_array_equal(after[:, 0], before[:, 1])
        np.testing.assert_array_equal(after[:, 1], -before[:, 0])


if __name__ == "__main__":
    unittest.main()
