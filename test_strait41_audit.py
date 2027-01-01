"""Synthetic tests of E41 independent grading, without any engine, files or models."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import strait41_audit as audit
from mqr.go import GoBoard


class AuditTest(unittest.TestCase):
    def test_normalization_and_edges(self):
        ops = audit.OPS
        np.testing.assert_array_equal(ops.sum(-1), 12)
        self.assertEqual(np.flatnonzero(ops[0, 24]).tolist(), [24])
        self.assertEqual(np.flatnonzero(ops[1, 0]).tolist(), [1, 10])
        self.assertEqual(np.flatnonzero(ops[2, 9]).tolist(), [18])
        self.assertEqual(ops[1, 4, 14], 4)
        self.assertEqual(ops[2, 4, 13], 6)
        self.assertEqual(ops[2, 34, 45], 3)
        self.assertEqual(ops[1, 9, 10], 0)

    def test_view_differences_order_and_integer_ties(self):
        raw = np.zeros((1, 3, 100), np.int64)
        points = np.array([[10, 2, 0, 1, *range(11, 23)]])
        raw[0, :, 10] = [500000, 600000, 100000]
        raw[0, :, 2] = [400000, 100000, 0]
        win, gap, tie = audit.decisions(raw, points, True)
        self.assertEqual(win[::3, 0, 0].tolist(), [False, True, True])
        self.assertEqual(tie[::3, 0, 0].tolist(), [False, False, True])
        self.assertEqual(gap[::3, 0, 0].tolist(), [1200000, 4800000, 0])
        # Reverse the menu. Exact ties continue to prefer physical point 2.
        points[0, :2] = [2, 10]
        self.assertFalse(audit.decisions(raw, points, True)[0][6, 0, 0])

    def test_tolerance_in_ownership_units(self):
        field = np.zeros((1, 3, 100), np.float64)
        points = np.arange(16)[None, :]
        for delta, expected in ((.99e-12, False), (1.e-12, False), (1.01e-12, True)):
            field[0, 0, 1] = delta
            win = audit.decisions(field, points, False)[0]
            self.assertEqual(win[0, 0, 0], expected)
        field[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(field, points, False)

    def test_symmetric_overlap_is_rejected(self):
        b = GoBoard.from_stones(10, black=[2, 18], white=[42])
        reflected = GoBoard.from_stones(10, black=[7, 11], white=[47])
        a, c = audit.canonical(b), audit.canonical(reflected)
        self.assertEqual(a, c)
        with self.assertRaises(ValueError):
            audit.isolation({'train': ({a}, {b'other'}), 'exam': ({b'start'}, {c})})

    def test_paired_contrasts_reuse_openings(self):
        win = np.zeros((9, 360, 120), bool)
        win[3:, :, :90] = True
        other = win.copy()
        other[3:, :, 87:] = False
        other[3:, :, 90] = True
        data = dict(full=win, static=other, prior=win, cut=win, now=win)
        result, history = audit.compare(data)
        self.assertTrue(history)
        self.assertEqual(result['static']['corrected'], 6*360*3)
        self.assertEqual(result['static']['worsened'], 6*360)
        np.testing.assert_allclose(result['static']['full_minus'], [2/120]*3)
        # Place all improvements at just one opening to expose pseudo-replication.
        other[:, 3:] = win[:, 3:]
        self.assertFalse(audit.compare(data)[1])

    def test_per_opening_counts_margin_bands_and_paired_errors(self):
        win = np.zeros((9, 6, 120), bool)
        win[:, :, :96] = True
        prior = win.copy()
        prior[4, 0, 0] = False
        prior[5, 0, 100] = True
        gaps = np.zeros_like(win, dtype=np.int64)
        gaps[4, 0, 0] = 600000
        gaps[5, 0, 100] = 2400000
        counts = np.full((9, 2), 288)
        out = audit.measures(win, prior, gaps, counts)
        self.assertTrue(out['meets_gate'])
        self.assertEqual(out['change']['all']['fixed'], 1)
        self.assertEqual(out['change']['all']['spoiled'], 1)
        self.assertEqual(out['change']['medium']['fixed'], 1)
        self.assertEqual(out['change']['large']['spoiled'], 1)
        counts[4, 0] -= 1
        counts[4, 1] += 1
        with self.assertRaises(ValueError):
            audit.measures(win, prior, gaps, counts)
        win[4, 0, 95] = False
        counts[4, 1] -= 1
        self.assertFalse(audit.measures(win, prior, gaps, counts)['meets_gate'])


if __name__ == '__main__':
    unittest.main()
