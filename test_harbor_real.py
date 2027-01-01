"""CPU-only synthetic checks for E34. No checkpoint or source corpus."""
import unittest

import numpy as np

from experiments.harbor_real_source import RIDE, select
from mqr.studies.harbor_real import centres, evidence, prepare, run, turn_memory


class TestHarborReal(unittest.TestCase):
    def test_slots_equal_ordered_window(self) -> None:
        x = np.arange(4 * 8 * 3).reshape(4, 8, 3)
        np.testing.assert_array_equal(turn_memory(x), turn_memory(x, direct=True))
        np.testing.assert_array_equal(turn_memory(x)[:, 2], x[:, -3])

    def test_ride_position_and_pair_deduplication(self) -> None:
        records = [(RIDE[0], "a", ("a", "b"), [0]*4),
                   (RIDE[1], "b", ("b", "a"), [0]*4),
                   (RIDE[0], "c", ("q", "p"), [0]*5),
                   (RIDE[1], "d", ("p", "q"), [0]*6),
                   (RIDE[1], "a", ("a", "b"), [0]*4)]
        rows, _ = select(records)
        self.assertEqual(len(rows["pairs"]), 1)
        a, b = rows["pairs"][0]
        self.assertNotEqual(a[1], b[1])
        self.assertNotEqual(a[2], b[2])
        self.assertEqual(len(a[3]), len(b[3]))

    def test_evidence_requires_two_per_class(self) -> None:
        y = np.array([0, 1, 0, 1])
        x = np.zeros((4, 2, 1))
        x[:, 0, 0] = y
        np.testing.assert_array_equal(evidence(x[:3], y[:3]), [0, 0])
        np.testing.assert_array_equal(evidence(x, y), [2, 0])
        np.testing.assert_array_equal(centres(x[::2], y[::2]), 0.)

    def test_paid_prefix_and_sealed_old_predictions(self) -> None:
        x = np.random.default_rng(34).normal(size=(48, 4, 8))
        y = np.arange(48) % 2
        courses = [(np.arange(i, i+8), np.arange(i+8, i+12)) for i in range(0, 48, 12)]
        old = prepare(x, y, courses, "transfer", 34)
        self.assertFalse(old[1].weights.flags.writeable)
        trial = run(x, y, courses, old, "transfer", False)
        y[40:] = 1 - y[40:]
        replay = run(x, y, courses, old, "transfer", False, 4)
        np.testing.assert_array_equal(replay.predictions, trial.predictions[:5])
        np.testing.assert_array_equal(replay.mixtures, trial.mixtures[:5])
        np.testing.assert_array_equal(replay.old_before, replay.old_after)


if __name__ == "__main__":
    unittest.main()
