"""Check the optional E12 solver against an independent full constrained fit."""
from __future__ import annotations

import unittest

import numpy as np

from mqr.studies.tide_checkpoint import dump, load
from mqr.studies.tide_qr import fit
from test_tide_checkpoint import ROOT, learner, offer, settle


class ProjectionTests(unittest.TestCase):
    def test_minimum_norm_with_and_without_old_questions(self) -> None:
        rng = np.random.default_rng(1233)
        for n in (0, 4, 13):
            w, old = rng.normal(size=(3, 15)), rng.normal(size=(n, 15))
            rows, labels = rng.normal(size=(2, 15)), rng.normal(size=(2, 3))
            delta = fit(w, old, rows, labels)
            rhs = np.vstack((np.zeros((n, 3)), labels-rows @ w.T))
            reference = np.linalg.lstsq(np.vstack((old, rows)), rhs, rcond=None)[0].T
            np.testing.assert_allclose(delta, reference, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(old @ delta.T, 0., atol=1e-11)
            np.testing.assert_allclose(rows @ (w+delta).T, labels, atol=1e-11)

    def test_nearly_collinear_old_questions(self) -> None:
        w = np.zeros((2, 6))
        old = np.eye(6)[:2]
        old[1] = old[0]+1.e-8*old[1]
        rows = np.eye(6)[2:4]+old
        delta = fit(w, old, rows, np.eye(2))
        np.testing.assert_allclose(old @ delta.T, 0., atol=1e-12)
        np.testing.assert_allclose(rows @ delta.T, np.eye(2), atol=1e-12)

    def test_rank_and_finite_checks(self) -> None:
        w = np.zeros((2, 4))
        a = np.eye(4)
        for old, rows in [(a[:3], a[2:]), (a[:2], a[1:3]), (a[:2], a[2:]*1.e-7),
                          (a[[0, 0]], a[2:]), (a[:2], np.full((2, 4), np.nan))]:
            with self.assertRaises(ValueError):
                fit(w, old, rows, np.eye(2))
        with self.assertRaises(ArithmeticError):
            fit(w, a[:2], a[2:], np.full((2, 2), np.nan))

    def test_switch_boundaries_and_legacy_replay(self) -> None:
        student = learner()
        rows = [settle(student, 0)[0]]
        with self.assertRaises(RuntimeError):
            student.enable_qr()
        rows.extend(settle(student, j)[0] for j in range(1, 12))
        old = dump(student, ROOT, rows)
        restored, _ = load(old, student.parent, ROOT)
        self.assertIsNone(restored.qr_from)
        self.assertEqual(dump(restored, ROOT, rows), old)
        student.enable_qr()
        migrated, _ = load(dump(student, ROOT, rows), student.parent, ROOT)
        self.assertEqual(migrated.qr_from, 1)
        np.testing.assert_array_equal(migrated.w, student.w)
        fresh = learner()
        fresh.enable_qr()
        rows = [settle(fresh, j)[0] for j in range(12)]
        self.assertTrue(fresh.index)
        replay, _ = load(dump(fresh, ROOT, rows), fresh.parent, ROOT)
        self.assertEqual(replay.qr_from, 0)
        np.testing.assert_array_equal(replay.w, fresh.w)
        other = learner()
        offer(other, 0)
        with self.assertRaises(RuntimeError):
            other.enable_qr()


if __name__ == '__main__':
    unittest.main()
