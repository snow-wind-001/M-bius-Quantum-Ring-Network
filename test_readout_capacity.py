"""Offline invariants of E1b and E2a. Run with python3 -m unittest test_readout_capacity."""
import unittest
from itertools import product

import numpy as np

from analysis.readout_math_verify import alias, arrangement, grouping, projection
from experiments.readout_capacity import Bank, encoder, lessons, ring, run_seed, words
from experiments.readout_pairs import assignment, expected


class CapacityChecks(unittest.TestCase):
    def test_orthogonal_delay(self) -> None:
        """Compare write columns with an explicit rotation at each time step."""
        for theta in [0, np.pi/8, np.pi/12, -np.pi/12]:
            h = np.zeros((4096, 3), dtype=complex)
            q = np.exp(1j * (np.pi*np.arange(1, 6, 2)/6 + theta))
            for b in words(12).T:
                h = h * q + b[:, None]/np.sqrt(3)
            self.assertTrue(np.allclose(h.view(float), words(12) @ ring(12, theta).T,
                                        atol=1e-12, rtol=0))
        dual = encoder("dual", 12)
        np.testing.assert_allclose(dual.T @ dual, np.eye(12), atol=1e-12)

    def test_sharp_counts(self) -> None:
        self.assertEqual(alias(6, 12)["distinct"], 729)
        self.assertEqual(alias(6, 7)["word"], .75)
        self.assertEqual(arrangement(12, 6), 2510)
        self.assertEqual(arrangement(12, 7), 3302)
        self.assertLess(projection()["max_mse_error"], 1e-11)

    def test_feedback_is_late(self) -> None:
        bank = Bank(encoder("register", 6))
        x = bank.design(np.ones((16, 6)))
        q, y = np.zeros(16, dtype=int), np.ones(16)
        self.assertEqual(bank.feedback(x, q, y)[0], 0)
        self.assertTrue((bank.beta[1:] == 0).all())
        self.assertEqual(bank.feedback(x, q, y)[0], 16)

    def test_permutations(self) -> None:
        _, q, orders = lessons(32001, 12)
        for order in orders.values():
            np.testing.assert_array_equal(np.sort(order), np.arange(512))
        np.testing.assert_array_equal(np.sort(orders["within"].reshape(-1, 16), axis=1),
                                      np.arange(512).reshape(-1, 16))
        self.assertTrue((np.diff(q[orders["blocked"]]) >= 0).all())
        stream = run_seed(32001)
        self.assertEqual(sum(stream["mismatch"].values()), 0)
        for order in orders:
            self.assertEqual(stream["runs"][f"12/dual/{order}"]["trace"][-1]["word"], 1)
            self.assertIsNone(stream["runs"][f"12/base/{order}"]["n80"])

    def test_pair_moments(self) -> None:
        self.assertEqual(grouping()["partitions"], 15)
        a, b = zip(*(list(product((-1, 1), repeat=2)) * 16))
        for mode, value in (("complete", 0), ("a", .625), ("b", .625), ("product", 4.375)):
            ix = assignment(list(a), list(b), 34001, mode)
            self.assertEqual(ix[2] + ix[3], list(range(32, 64)))
            for win in ix[:2]:
                self.assertEqual(expected(win, list(a), list(b)), value)


if __name__ == "__main__":
    unittest.main()
