"""Checks for the distinction between retention of an aggregate and of a decision."""
import unittest

from analysis.lagoon_holdout import audit


class BlindTrajectoryTest(unittest.TestCase):
    @staticmethod
    def history(items: list[set[int]]) -> list[dict]:
        return [dict(after=8*(i+1), correct=len(row), parts=32+len(row),
                     trial_hits=[[1, 1, int(j in row)] for j in range(16)])
                for i, row in enumerate(items)]

    def test_recovery_does_not_hide_item_loss(self) -> None:
        result = audit(self.history([{0}, {1}, {0, 1}, {0}, {0}, {0}]))
        self.assertEqual(result["first_lost"], 1)
        self.assertEqual(result["first_missing"], 0)
        self.assertEqual(result["lost"], 2)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["from_first"], 0)
        self.assertEqual(result["drawdown"], 1/16)

    def test_never_solved_is_not_retained(self) -> None:
        result = audit(self.history([set()]*6))
        self.assertEqual(result["ever"], 0)
        self.assertEqual(result["lost"], 0)
        self.assertEqual(result["last"], 0)

    def test_initial_loss_is_counted_even_if_recovered(self) -> None:
        result = audit(self.history([{0, 1}, set(), {1}, {0}, {0, 1}, {0, 1}]))
        self.assertEqual(result["first_lost"], 2)
        self.assertEqual(result["from_first"], 2/16)
        self.assertEqual(result["first_missing"], 0)


if __name__ == "__main__":
    unittest.main()
