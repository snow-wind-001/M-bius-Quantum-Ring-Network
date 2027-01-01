"""NumPy-only offline tests for the separate E46 transfer audit."""

from __future__ import annotations

import unittest

import numpy as np

from analysis import strait46_shared_audit as audit


class TransferAuditTest(unittest.TestCase):
    def test_unit_key_and_ambiguity(self):
        x = audit.key(2, 1, None)
        np.testing.assert_array_equal(x, audit.key(2, 1, 8))
        keys = np.stack([audit.key(2, 1, i) for i in range(1, 28)])
        np.testing.assert_allclose(np.linalg.norm(keys, axis=1), 1., atol=1.e-14)
        self.assertEqual(len(np.unique(keys.round(12), axis=0)), 27)

    def test_first_bit_preserves_source_weight_and_marginals(self):
        scores = np.array([1., 3., 2.])
        earlier = [np.array([.4, .5, .1]), np.array([.3, .2, .5])]
        args = (earlier, np.array([.2, .2, .6]), scores)
        before, routes = audit.posterior(*args, [])
        after, new = audit.posterior(*args, [np.linspace(-1., 1., 9)])
        np.testing.assert_allclose(routes, new, rtol=0., atol=1.e-14)
        np.testing.assert_allclose(before.sum(0), after.sum(0), rtol=0., atol=1.e-14)
        self.assertGreater(np.abs(before-after).max(), .01)

    def test_independent_dual_correction(self):
        keys = np.eye(14)[:2]
        normals = np.eye(9)[:2]
        extra, ok, steps = audit.correction(keys, normals, np.array([-.6, .2]))
        self.assertTrue(ok)
        self.assertEqual(steps, 1)
        np.testing.assert_allclose(extra, .6*np.outer(normals[0], keys[0]))
        _, feasible, _ = audit.correction(0.*keys, normals, np.array([-.3, .4]))
        self.assertFalse(feasible)

    def test_impossible_same_key_returns_to_old_margin(self):
        x = np.eye(14)[0]
        z = np.eye(9)[0]
        w = np.outer(z, x)
        anchor = np.r_[x, z, 1.][None]
        values = []
        for mode in audit.MODES:
            learned, backup, _ = audit.calculate(mode, w, x, -z, anchor)
            values.append(z@learned@x)
            self.assertEqual(backup, int(mode == 'preserve'))
        np.testing.assert_allclose(values, [-1., 1., .75], atol=1.e-12)

    def test_compensation_direction_and_radial_cap(self):
        x = np.eye(14)[0]
        old = (x+np.eye(14)[1])/np.sqrt(2.)
        z = np.eye(9)[1]
        w = np.outer(z, old)
        target = -z
        anchor = np.r_[old, z, 1.][None]
        learned, backup, _ = audit.calculate('preserve', w, x, target, anchor)
        self.assertEqual(backup, 0)
        self.assertGreater(z@learned@old, .75)
        self.assertLess(z@learned@x, 0.)
        self.assertAlmostEqual(np.linalg.norm(learned-w), np.linalg.norm(target-w@x))

    def test_tie_and_failure_rules(self):
        self.assertEqual(audit.action(-1.e-12, True), 1)
        self.assertEqual(audit.action(1.e-12, False), 0)
        self.assertEqual(audit.action(1.1e-12, False), 1)
        starts, lasting = audit.deadlines(np.array([[34560, 0, 34561, 0, 34560],
                                                  [0, 0, 0, 0, 0], [0, 34560, 0, 0, 0]]))
        np.testing.assert_array_equal(starts, [0, 5, 1])
        np.testing.assert_array_equal(lasting, [4, 5, 5])

    def test_opening_rescore_detects_changed_outcome(self):
        weights = np.zeros((109, 126))
        features = np.zeros((9, 360, 16))
        tie = np.zeros((360, 120), bool)
        bank = (features, tie, {1: np.zeros((1, 360, 120), bool)})
        records = np.zeros((1, 109, 120), np.uint16)
        records[0, :3] = 360
        args = (weights, [(0, 0, [], 0, 1)], np.eye(14)[:1], np.array([2]), records, bank)
        self.assertEqual(audit.validate_scores(*args), 360)
        records[0, 1, 61] -= 1
        with self.assertRaisesRegex(ValueError, 'incorrect exam counts'):
            audit.validate_scores(*args)

    def test_gate_boundaries(self):
        effects = dict(drop=[0., 0., -.01], minimum=[0., .01, 0.], novel_time=[0., 0., .25],
                       novel_score=[0., -.009, 0.], novel_pass=[0., -.05, 0.])
        counts = dict(nonzero=95, n=100, ratio=.75, failures=0, slack=-1.e-9)
        self.assertTrue(all(audit.verify_gates(effects, counts).values()))
        effects['novel_score'][1] = -.01
        counts['nonzero'] = 94
        status = audit.verify_gates(effects, counts)
        self.assertFalse(status['steps'])
        self.assertFalse(status['score'])


if __name__ == '__main__':
    unittest.main()
