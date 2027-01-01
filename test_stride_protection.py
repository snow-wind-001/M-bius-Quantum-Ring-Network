"""Synthetic checks for the E11 post-hoc projection intervention. No local bank needed."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.stride_protection import (
    K, SignedTable, ablate, action_bank, interval, margins, retention, update,
)
from mqr.studies.stride_student import code_row
from test_stride_student import Q, code, make_student, teach


class ProtectionTests(unittest.TestCase):
    def test_both_increments_fit_new_labels_and_match_joint_minimum_norm(self) -> None:
        rng = np.random.default_rng(2261)
        for project in (True, False):
            s = make_student()
            s.w[:] = rng.normal(size=s.w.shape)
            s.c = rng.normal(size=(4, s.w.shape[1]))
            old = s.w.copy()
            rows = rng.normal(size=(2, s.w.shape[1]))
            y = np.stack([code_row(-8)]*2)
            system = np.vstack([s.c, rows]) if project else rows
            rhs = system @ old.T
            rhs[-2:] = y
            expected = np.linalg.lstsq(system, rhs-system @ old.T, rcond=None)[0].T
            info = update(s, (0, 1), rows, -8, project)
            np.testing.assert_allclose(s.w-old, expected, atol=2e-13, rtol=0)
            np.testing.assert_allclose(s.w @ rows.T, y.T, atol=2e-13, rtol=0)
            self.assertAlmostEqual(np.linalg.norm(expected), info["step"], places=12)
            if project:
                np.testing.assert_allclose((s.w-old) @ s.c[:-2].T, 0., atol=1e-12, rtol=0)
            else:
                self.assertGreater(np.linalg.norm((s.w-old) @ s.c[:-2].T), .1)

    def test_concentrated_keys_overwrite_without_projection(self) -> None:
        a, b = make_student(), make_student()
        first, second = code(0, 4), -code(2, 10)
        x = np.stack([np.r_[1., q.cue] for q in Q[4:6]])
        z = np.stack([np.r_[1., q.cue] for q in Q[6:8]])
        z[:, 1:] = .8*x[:, 1:]+.6*z[:, 1:]
        for s, project in ((a, True), (b, False)):
            update(s, (0, 1), x, first, project)
            update(s, (1, 2), z, second, project)
            self.assertEqual(s.read((1, 2), Q[7]), second)
        self.assertEqual(a.read((0, 1), Q[4]), first)
        self.assertEqual(b.read((0, 1), Q[4]), second)
        self.assertTrue(margins(x @ a.w.T, np.array([first, first]))["bound"] > .99)
        self.assertLess(margins(x @ b.w.T, np.array([first, first]))["min_margin"], 0.)

    def test_signed_score_certificate_for_all_codes(self) -> None:
        vec = np.r_[np.arange(1, K+1), -np.arange(1, K+1)]
        y = np.stack([code_row(c) for c in vec])
        rng = np.random.default_rng(689)
        cert = margins(y+rng.uniform(-.21, .21, y.shape), vec)
        self.assertGreaterEqual(cert["min_margin"], cert["bound"])
        self.assertGreater(cert["bound"], 0.)
        self.assertEqual(cert["certified"], 1.)
        wrong = y.copy()
        wrong[:, -1] *= -1.
        self.assertEqual(margins(wrong, vec)["min_margin"], -1.)

    def test_first_binding_vs_local_drift_and_alias(self) -> None:
        rng = np.random.default_rng(423)
        bits = rng.choice([-1, 1], (32, 5, 4))
        slot = code(0, 4)
        bank = action_bank(bits)
        np.testing.assert_array_equal(bank[slot], bits[:, 0, 0]*bits[:, 1, 0])
        np.testing.assert_array_equal(bank[-slot], -bank[slot])
        current = np.array([[-slot, slot, -slot]])
        result = retention(bank, np.array([slot]), current, current, np.zeros((1, 3)), {0, 1})
        self.assertEqual(result["code_vs_last"], 0.)
        self.assertEqual(result["action_vs_last"], 0.)
        self.assertEqual(result["code"], 2/3)
        self.assertEqual(result["action"], 2/3)
        self.assertEqual(result["action_P"], 0.)
        self.assertEqual(result["action_T"], result["action_H"])
        self.assertEqual(result["min_signed"], -1.)
        self.assertEqual(result["missing"], 0.)
        self.assertEqual(result["worst_keep"], 0.)

    def test_table_is_90_bytes_and_immutable(self) -> None:
        table = SignedTable()
        self.assertEqual(table.words.nbytes, 90)
        self.assertEqual(table.read((1, 5)), 0)
        table.publish((1, 5), -160)
        table.publish((2, 4), 160)
        self.assertEqual(table.read((1, 5)), -160)
        for args in (((1, 5), 8), ((1, 3), 161), ((1, 3), 0)):
            with self.assertRaises(ValueError):
                table.publish(*args)

    def test_fixed_path_skips_rejections_and_matches_end_student(self) -> None:
        s = make_student("factor")
        first, second = code(0, 4), -code(0, 12)
        teach(s, (0, 1), first, 4)
        teach(s, (2, 3), second, 6, invert=True)
        teach(s, (0, 2), second, 6)
        self.assertEqual(s.codes, [first, second])
        start = s.w.copy()
        bits = np.random.default_rng(83).choice([-1, 1], size=(128, 5, 4))
        data = ablate(s, {(0, 1): Q[4:7], (0, 2): Q[6:9]}, bits)
        self.assertEqual(data["targets"], [first, second])
        for mode in ("project", "table"):
            t = data["modes"][mode]
            self.assertEqual(t["summary"]["end_action"], 0.)
            self.assertEqual(t["summary"]["mean_code"], 0.)
            self.assertIsNone(t["steps"][0][t["fields"].index("code")])
        np.testing.assert_array_equal(s.w, start)
        self.assertEqual(interval(np.ones(32)), [1., 1., 1.])
        with self.assertRaises(ValueError):
            interval(np.ones(31))


if __name__ == "__main__":
    unittest.main()
