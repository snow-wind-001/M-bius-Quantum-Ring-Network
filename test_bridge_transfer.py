"""Offline, exact regression checks for the transfer mechanism audit."""

from fractions import Fraction as F
import unittest

from analysis import bridge_transfer_verify as transfer


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = transfer.verify()

    def test_realizability_and_threshold(self) -> None:
        truth = (1,)*5
        self.assertTrue(transfer.qualifies((-1, 1, 1, 1, 1), truth))
        self.assertFalse(transfer.qualifies((-1, -1, 1, 1, 1), truth))
        with self.assertRaises(ValueError):
            transfer.certified([], truth)
        with self.assertRaises(ValueError):
            transfer.certified([(-1,)*5], truth)

    def test_student_uses_only_observed_roles(self) -> None:
        self.assertEqual(transfer.published(-1, {}), (1, -1))
        self.assertEqual(transfer.published(-1, {1: 1}), (-1, 1))
        self.assertEqual(transfer.published(-1, {1: 1, 0: 1}), (1, 1))

    def test_order_history_interaction(self) -> None:
        early, late = (self.audit["contrasts"][name] for name in ("early", "late"))
        self.assertEqual(early["student_wait_saved"], 4)
        self.assertEqual(late["student_wait_saved"], 28)
        self.assertEqual(self.audit["order_history_interaction"], 24)
        self.assertEqual(late["trusted_certificate_wait_saved"], 48)
        self.assertEqual(late["common_unrestricted_certificate_wait_saved"], 0)

    def test_censoring_can_hide_behind_equal_restricted_times(self) -> None:
        late, one = (self.audit["two_roles"][name]["1/2"]["student"]
                     for name in ("late", "one_only"))
        self.assertEqual(late["restricted_wait"], one["restricted_wait"])
        self.assertEqual((late["first_at_64"], late["censored"]), (F(1, 2), 0))
        self.assertEqual((one["first_at_64"], one["censored"]), (0, F(1, 2)))

    def test_wrong_relation_recovery(self) -> None:
        row = self.audit["two_roles"]["late"]["0"]
        self.assertEqual(row["student"]["cdf"], [0, 0, 0, 0, 1])
        self.assertEqual(row["hard_reuse_point_accuracy_pass"], [0]*5)

    def test_iid_distribution(self) -> None:
        groups = self.audit["two_roles"]
        self.assertEqual(groups["iid_1/64"], groups["iid_63/64"])
        uniform = groups["iid_1/2"]["1/2"]
        self.assertEqual(uniform["student"]["cdf"][1], 1-F(1, 2**16))
        self.assertEqual(uniform["unrestricted_certificate"]["cdf"][1], 1-F(2, 2**16))

    def test_forest_counterfactuals(self) -> None:
        rows = self.audit["four_roles"]
        for grouping, student, certificate in [
                ("balanced", [15, 14, 12, 8], [16]*4),
                ("blocked", [49, F(116, 3), 26, 8], [64, 56, 44, 16])]:
            for edges in range(4):
                row = rows[grouping][str(edges)]
                self.assertEqual(row["student"]["restricted_wait"], student[edges])
                self.assertEqual(row["certificate"]["restricted_wait"], certificate[edges])

    def test_fixed_vs_first_hit(self) -> None:
        paths = self.audit["binary_trees"]
        self.assertEqual(len(paths), 8)
        self.assertTrue(all(row["best_fixed_pass"][1] == F(1, 2) for row in paths))
        self.assertTrue(all(row["best_first_pass_by_one"] == F(3, 4) for row in paths))

    def test_certificate_is_not_a_student_speed_order(self) -> None:
        example = self.audit["nested_counterexample"]
        self.assertEqual((example["control"]["N80"], example["control"]["tau"]), (0, 64))
        self.assertEqual((example["experienced"]["N80"], example["experienced"]["tau"]), (32, 32))


if __name__ == "__main__":
    unittest.main()
