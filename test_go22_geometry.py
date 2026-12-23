"""Go22 deterministic geometry and scalar decision capacity checks."""

import unittest
from itertools import product

import torch

from analysis.go22_geometry import (
    DELAYS, DTYPE, TOL, audit_schedules, capacity, columns, schedules, simulate, threshold_bound,
)


class GeometryTests(unittest.TestCase):
    def test_all_impulses_and_decay_spectra(self):
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            report = audit_schedules()
        finally:
            torch.set_num_threads(threads)
        self.assertEqual(report["schedules"], 924)
        self.assertEqual(len(report["rows"]), 16)
        for row in report["rows"]:
            self.assertLess(row["max_error"], TOL)
            for split, size in (("teaching", 472), ("sealed", 452)):
                spectrum = row[split]
                self.assertEqual(spectrum["count"], size)
                self.assertEqual(spectrum["min_rank"], spectrum["max_rank"])
                if row["kind"] == "fourier":
                    self.assertEqual(spectrum["min_rank"], 12)
                    for field, delay in (("min_singular", 55), ("max_singular", 11)):
                        target = row["rho"] ** (delay + row["delay"])
                        self.assertAlmostEqual(spectrum[field], target, places=12)
                else:
                    self.assertEqual(spectrum["min_rank"], 4)
                    self.assertLess(spectrum["min_singular"], TOL)

    def test_fifo_coordinates_match_signed_words_through_six_writes(self):
        words = torch.tensor(list(product((-1.0, 1.0), repeat=6)), dtype=DTYPE)
        f = columns("fourier", 6)
        for n in range(1, 7):
            expected = words[:, :n] @ columns("register", n).T
            state = words[:, :n] @ columns("fourier", n).T
            torch.testing.assert_close(state @ f, expected, atol=TOL, rtol=0)
        order, _, _ = schedules()
        states = simulate(order[[0, -1]], "fourier", 1.0)
        self.assertEqual(set(states), set(DELAYS))
        for d in DELAYS:
            torch.testing.assert_close(states[d][0], states[0][1], atol=TOL, rtol=0)

    def test_capacity_ceiling_and_seventh_write_collision(self):
        result = capacity()
        self.assertLess(max(result["basis_errors"].values()), TOL)
        ring = result["capacity"]["fourier"]
        self.assertLess(ring["6"]["max_abs_overlap"], TOL)
        for n in (7, 12, 13):
            self.assertEqual(ring[str(n)]["rank"], 6)
            self.assertAlmostEqual(ring[str(n)]["max_abs_overlap"], 1)
            self.assertEqual(result["capacity"]["register"][str(n)]["discarded"], n - 6)
        self.assertAlmostEqual(ring["7"]["first_last_dot"], -1)
        self.assertAlmostEqual(ring["13"]["first_last_dot"], 1)
        self.assertEqual(result["capacity"]["repeated"]["6"]["rank"], 2)
        distances = result["collision"]["state_distances"]
        self.assertLess(distances["fourier"], TOL)
        self.assertEqual(distances["register"], 2.0)

    def test_nested_threshold_oracle(self):
        result = threshold_bound()
        self.assertEqual(result["distances"], {"0": 5, "1": 9, "2": 2})
        self.assertEqual(result["accuracy"], 51 / 64)
        self.assertEqual(result["all_correct"], 5 / 16)

    def test_shared_answer_with_independent_thresholds(self):
        canonical = threshold_bound("ACD")
        self.assertEqual(canonical["accuracy"], 20 / 24)
        self.assertEqual(canonical["orders_by_hits"], {"20": 6})
        raw = threshold_bound("AACD")
        self.assertEqual(raw["orders_by_hits"], {"26": 12, "27": 8, "28": 4})
        self.assertEqual(raw["threshold_order"], (2, 0, 1, 3))
        self.assertEqual(raw["accuracy"], 28 / 32)
        self.assertEqual(raw["all_correct"], 4 / 8)


if __name__ == "__main__":
    unittest.main()
