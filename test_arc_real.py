"""E31. Synthetic user histories only. No MovieLens file, Qwen weights or network needed."""
from dataclasses import replace
import unittest

import numpy as np

from experiments.arc_real import attainment, paired
from experiments.arc_real_return import later
from mqr.studies.arc_real import (
    ADDRESS, BLOCKS, Batch, Catalog, CHEAP, COSTS, GROUPS, Store, bits, design, fit, replay,
    timeline, trajectory, vector,
)
from mqr.studies.arc_real_return import (
    archive, bounded_gain, correct, deploy, fit_gain, fit_prior,
)


def users() -> list[np.ndarray]:
    rng = np.random.default_rng(83)
    return [np.column_stack((np.full(210, i), rng.permutation(210), rng.integers(1, 6, 210),
                             np.arange(210) // 3)) for i in range(1, 26)]


class TestReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(84)
        x = rng.normal(size=(210, 35))
        for block in BLOCKS:
            x[:, block] /= np.linalg.norm(x[:, block], axis=1, keepdims=True)
        x[:, 0] = 1.
        cls.table = Catalog(x, rng.uniform(.2, .8, size=(210, 4)))
        cls.batch, _ = Batch.make(users(), 3101)
        cls.weights = fit(cls.batch, cls.table)

    def test_boundary_and_later(self) -> None:
        p = timeline(users()[0])
        self.assertEqual(len(p), 12)
        self.assertTrue(all(a[-1, 3] < b[0, 3] for a, b in zip(p, p[1:])))
        batch, idx, _ = later(users(), self.batch, 3111)
        self.assertTrue((batch.teaching[:, 0, 0, 3] > self.batch.revisit[idx, -1, -1, 3]).all())

    def test_invalid_histories(self) -> None:
        a = users()[0]
        with self.assertRaises(ValueError):
            timeline(a[::-1])
        with self.assertRaises(ValueError):
            Batch.make([a, a], 2)
        a[7, 1] = a[0, 1]
        with self.assertRaises(ValueError):
            Batch.make([a], 2)

    def test_unknown_and_duplicate_address(self) -> None:
        h = Store(2, 35)
        t = np.array([3, 1])
        h.enter(t, np.ones((2, 35)))
        old = h.read()
        with self.assertRaises(ValueError):
            h.enter(t, np.zeros((2, 35)))
        with self.assertRaises(ValueError):
            h.enter(t - 2, np.zeros((2, 35)))
        np.testing.assert_array_equal(h.read(), old)

    def test_addresses_and_direct_state(self) -> None:
        np.testing.assert_array_equal(ADDRESS @ ADDRESS.T, np.eye(4))
        rng = np.random.default_rng(85)
        a, b = Store(25, 35), Store(25, 35, direct=True)
        for t in self.batch.task.T:
            v = rng.normal(size=(25, 35))
            a.enter(t, v)
            b.enter(t, v)
            np.testing.assert_allclose(a.read(), b.read(), atol=1.e-14, rtol=0.)

    def test_design_and_causal_readout(self) -> None:
        rng = np.random.default_rng(86)
        h = rng.normal(size=(25, 4, 35))
        f = rng.normal(size=(25, 8, 35))
        key = self.batch.task[:, 0]
        w = self.weights["all"]
        predicted = np.einsum("nkd,nd->nk", f, vector(h, key, w))
        dual = np.einsum("nkd,nd->nk", design(h, f), w[key].reshape(25, 16))
        np.testing.assert_allclose(predicted, dual, atol=1.e-14, rtol=0.)

    def test_verdict_and_locality(self) -> None:
        rows = np.zeros((4, 5, 4), dtype=int)
        rows[..., 2] = np.arange(1, 6)
        labels = bits(rows, np.arange(4))
        self.assertEqual(labels[0].tolist(), [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(labels[3], labels[1] + labels[2])
        changed = self.batch.teaching.copy()
        changed[:, 2:, :, 2] = 1
        w = self.weights["all"]
        a = replay(self.batch, self.table, w, CHEAP)
        b = replay(replace(self.batch, teaching=changed), self.table, w, CHEAP)
        np.testing.assert_array_equal(a.predictions[:, :2], b.predictions[:, :2])

    def test_paid_only_and_held_labels(self) -> None:
        w = self.weights["all"]
        a = replay(self.batch, self.table, w, CHEAP)
        poisoned = replace(self.batch, teaching=self.batch.teaching.copy(),
                           exam=self.batch.exam.copy(), revisit=self.batch.revisit.copy())
        poisoned.teaching[:, 1:, 6:, 2] = -1
        poisoned.exam[..., 2] = -1
        poisoned.revisit[..., 2] = -1
        b = replay(poisoned, self.table, w, CHEAP)
        np.testing.assert_array_equal(a.predictions, b.predictions)
        np.testing.assert_array_equal(a.old, b.old)
        np.testing.assert_array_equal(a.refreshed, b.refreshed)
        self.assertLess(a.drift, 1.e-14)

    def test_prefix_budget_and_archive(self) -> None:
        w = self.weights["all"]
        official = replay(self.batch, self.table, w, CHEAP)
        curve, depth = trajectory(self.batch, self.table, w)
        pos = [COSTS.index(k) for k in CHEAP]
        np.testing.assert_allclose(curve[:, np.arange(4), pos], official.predictions, atol=1.e-14)
        np.testing.assert_allclose(depth[:, -1], official.predictions[:, -1], atol=1.e-14)
        history, frozen = archive(self.batch, self.table, w)
        for j, t in enumerate(self.batch.task.T):
            predicted = self.table.score(self.batch.exam[:, j, :, 1], t, frozen[np.arange(25), t])
            np.testing.assert_allclose(predicted, official.predictions[:, j], atol=1.e-14)
            np.testing.assert_allclose(history[np.arange(25), t],
                                       self.table.evidence(self.batch.teaching[:, j, :CHEAP[j]], t),
                                       atol=1.e-14)

    def test_prefix_leakage_and_missing_outcomes(self) -> None:
        table = self.table
        w = self.weights["all"]
        history, _ = archive(self.batch, table, w)
        new, _, _ = later(users(), self.batch, 3112)
        prior = fit_prior(new, history, table, "all")
        where = slice(2, 8)
        gain = fit_gain(self.batch, table, "all", where)
        original = deploy(new, table, history, prior, gain, where, "correct")
        new.teaching[:, :, :2, 2] = 0
        new.exam[..., 2] = 0
        new.revisit[..., 2] = 0
        check = deploy(new, table, history, prior, gain, where, "correct")
        for a, b in zip(original, check):
            np.testing.assert_array_equal(a, b)

    def test_stable_gain_and_innovation(self) -> None:
        rng = np.random.default_rng(87)
        x = self.table.x[:60].reshape(10, 6, 35)
        gain = bounded_gain(rng.normal(size=(10, 4)), 6)
        self.assertTrue((gain >= 0.).all())
        self.assertLessEqual(gain.sum(1).max(), 1 / 6 + 1.e-14)
        root = np.sqrt(gain[:, GROUPS])
        e = rng.normal(size=(10, 35)) * root
        truth = rng.normal(size=(10, 35))
        y = np.einsum("nkd,nd->nk", x, truth)
        np.testing.assert_allclose(correct(truth, x, y, gain), truth, atol=1.e-14)
        change = correct(truth + e, x, y, gain) - truth
        scale = np.where(root > 0, root, 1)
        self.assertTrue((np.linalg.norm(change / scale, axis=1)
                         <= np.linalg.norm(e / scale, axis=1) + 1.e-12).all())
        with self.assertRaises(ValueError):
            correct(truth, x, y, np.ones_like(gain))

    def test_retain_unreached_and_paired_intervals(self) -> None:
        counts = attainment(np.array([[.8, 0., 0.], [.1, .2, .4], [0., .9, .9]]))
        self.assertEqual(counts["never"], 1)
        self.assertEqual(counts["below_after_crossing"], 1)
        self.assertEqual(counts["cumulative"], [1, 2, 2])
        ci = paired({"identical": np.zeros(6)}, 2)
        self.assertEqual(ci["identical"], [0., 0., 0.])


if __name__ == "__main__":
    unittest.main()
