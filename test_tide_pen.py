"""Offline E12 external checks. Synthetic observations only, no checkpoints required."""
from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np

from experiments import tide_pen as pen


class PenInputTests(unittest.TestCase):
    def test_orthogonal_write_and_frozen_classifier(self) -> None:
        rng = np.random.default_rng(1241)
        x = rng.uniform(0, 1, (50, 16))
        y = rng.integers(10, size=50)
        u = x.reshape(-1, 8, 2)
        self.assertTrue(np.array_equal(pen.ring(u), u))
        digit = pen.Reader.fit(x, y, size=12)
        phi = pen.kernel(x, x[:12])
        expected = np.linalg.lstsq(np.vstack((phi, np.sqrt(.03)*np.eye(12))),
                                   np.vstack((np.eye(10)[y], np.zeros((12, 10)))), rcond=None)[0]
        np.testing.assert_allclose(digit.weights, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(digit.predict(x), np.argmax(phi @ expected, axis=1))
        x.fill(0)
        self.assertTrue(digit.centers.any())
        self.assertFalse(digit.weights.flags.writeable)
        with self.assertRaises(ValueError):
            pen.Reader.fit(x, y, 54)

    def test_manifest_separation_is_label_free_and_repeatable(self) -> None:
        chunks = np.split(np.arange(2000), 4)
        pools = pen.split(tuple(chunks))
        manifest = pen.manifests(pools, 14305)
        for x, y in zip(manifest, pen.manifests(pools, 14305)):
            np.testing.assert_array_equal(x, y)
        lessons, test, end, lottery = manifest
        self.assertEqual(lessons.shape, (64, 12, 32, 5))
        self.assertTrue((lottery[..., 0] < lottery[..., 1]).all())
        for label, block in zip(("teach", "monitor", "process", "end"),
                                (lessons[:, :8], lessons[:, 8:], test, end)):
            self.assertTrue(np.isin(block, pools[label]).all())
            sorted_windows = np.sort(block.reshape(-1, 160), axis=1)
            self.assertTrue((np.diff(sorted_windows, axis=1) > 0).all())
        with self.assertRaises(ValueError):
            pen.split((chunks[0], chunks[1], chunks[2], chunks[1]))

    def test_public_questions_reorder_the_old_atom_channels(self) -> None:
        base = Mock(atoms=[20, 11, 33, 18])
        base.retrieve.side_effect = lambda k: ([18, 33, 11, 20][k], True)
        cols = pen.bridge(base, [list(range(4))])
        self.assertEqual(cols.tolist(), [3, 1, 2, 0])
        base.retrieve.side_effect = lambda _: (20, False)
        with self.assertRaises(ValueError):
            pen.bridge(base, [list(range(4))])

    def test_targets_use_digits_and_observations_use_predictions_only(self) -> None:
        rng = np.random.default_rng(1243)
        truth = rng.integers(10, size=160)
        predicted = truth.copy()
        predicted[0] = (predicted[0]+1) % 10
        ids = np.arange(160).reshape(32, 5)
        columns = np.array([3, 0, 2, 1])
        bits = pen.observe(ids, predicted, columns)
        np.testing.assert_array_equal(bits[:, :, 3], 2*(predicted[ids] % 2)-1)
        np.testing.assert_array_equal(bits[:, :, 0], 2*(predicted[ids] >= 5)-1)
        rule = (0, 3, 6, -1)
        y = pen.targets(ids, truth, rule)
        oracle = pen.oracle(rule, columns)
        signed = pen.core.value(pen.core.products(bits), oracle)
        np.testing.assert_array_equal(signed, pen.targets(ids, predicted, rule))
        self.assertEqual((signed != y).sum(), 1)
        with self.assertRaises(ValueError):
            pen.targets(ids, truth, (0, 1, 9, -1))


class TransferTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(13933)
        self.w = rng.choice([-1, 1], (12, 32, 5, 4))
        self.draw = np.tile([0, 1], (12, 1))
        self.ref = np.array([0, 5, 11])
        self.y = self.w[:, :, 0, 0]*self.w[:, :, 1, 1]*self.w[:, :, 2, 3]
        self.w[8:, 1, 0, 0] *= -self.y[8:, 1]*self.y[8:, 0]
        self.y[8:, 1] = -self.y[8:, 0]

    def test_only_paid_verdicts_reach_the_filter(self) -> None:
        for mode in pen.ARMS:
            first, second = pen.core.Tracker(mode), pen.core.Tracker(mode)
            args = self.ref, self.w, self.draw
            row = pen.lesson(first, *args, self.y, (.2, -.2))
            self.assertEqual(row["paid"], sum(len(t[2]) for t in row["trace"])+8)
            y = -self.y
            for j, (_, _, ids, a, correct) in enumerate(row["trace"]):
                y[j, ids] = self.y[j, ids]
                self.assertEqual(correct, (self.y[j, ids] == np.array(a)).tolist())
            other = pen.lesson(second, *args, y, (.2, -.2))
            self.assertEqual(row["trace"], other["trace"])
            self.assertEqual(row["hits"], other["hits"])
            self.assertEqual(row["monitor"]+other["monitor"], 8)
            np.testing.assert_array_equal(first.fast, second.fast)
            np.testing.assert_array_equal(first.mass, second.mass)
            if mode == "active":
                self.assertEqual(row["monitor"], 8)
                self.assertNotEqual(row["code"], 0)
                self.assertEqual(other["code"], 0)

    def test_unreached_and_rejected_remain_in_the_denominator(self) -> None:
        row = pen.lesson(pen.core.Tracker("static"), self.ref, self.w,
                         self.draw, self.y, (.2, -.2))
        row["code"] = 0
        x = pen.core.products(self.w[0])
        impossible = -self.y[0]
        pen.score(row, row["candidate"], np.zeros((8, 32), dtype=bool),
                  (x, impossible), (x, impossible), .2)
        self.assertEqual(row["cost"], 24)
        self.assertFalse(row["qualified"])
        self.assertIsNone(row["n80"])
        self.assertEqual(row["capped"], 16)
        self.assertEqual(row["oracle"], 0.)
        self.assertEqual(pen.interval(np.ones(32)), [1., 1., 1.])


if __name__ == "__main__":
    unittest.main()
