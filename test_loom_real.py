"""E32. Synthetic only. No archives, checkpoints, network access or real users."""
from dataclasses import replace
import unittest

import numpy as np

from analysis.loom_real_coverage import DAY, last_used, paths
from experiments.loom_real import Cohort, per_user, play, reach
from experiments.loom_real_transport import budgets, forecasts
from mqr.studies.loom_real import (
    FilterSpec, Student, covariance, distributions, metrics, nodes, observations, pair_stats, predict,
)
from mqr.studies.loom_real_transport import admissible, decomposition, transfer, transport


def sample() -> tuple[Cohort, FilterSpec, np.ndarray]:
    rng = np.random.default_rng(3208)
    x = np.column_stack((np.ones(100), rng.normal(size=(100, 2)) / 3))
    b = rng.normal(size=(2, 4, 4))
    blocks = b @ b.transpose(0, 2, 1) / 10.
    table = FilterSpec(x, nodes(rng.random((100, 5)) + 1), covariance(blocks, 3))
    domain = np.arange(100) % 2
    rows = []
    for u in range(12):
        old = np.column_stack((np.full(50, u), np.arange(0, 100, 2), rng.integers(1, 6, 50),
                               np.r_[np.arange(16), DAY + np.arange(100, 134)]))
        target = np.column_stack((np.full(50, u), np.arange(1, 100, 2), rng.integers(1, 6, 50),
                                  np.arange(50) + DAY + 15))
        rows.append((old, target, -1))
    batch, _ = Cohort.make(rows, domain)
    return batch, table, blocks


class TestLoom(unittest.TestCase):
    def setUp(self) -> None:
        self.batch, self.spec, self.blocks = sample()

    def test_e31_cut_and_strict_tie(self) -> None:
        raw = np.column_stack((np.zeros(200, int), np.arange(200), np.ones(200, int), np.arange(200)))
        self.assertEqual(last_used(raw[:63]), -1)
        self.assertEqual(last_used(raw[:74]), 63)
        self.assertEqual(last_used(raw[:80]), 79)
        self.assertEqual(last_used(raw[:153]), 143)
        self.assertEqual(last_used(raw), 159)
        later = raw.copy()
        later[:, 3] += DAY + 18
        later[8:10, 3] = later[7, 3]
        a, b, c = paths((raw, later, 2), 0, 16, 8, "new_both")
        self.assertEqual(a[0, 3], 3)
        self.assertEqual(b[0, 3] - a[-1, 3], DAY)
        self.assertEqual(c[0, 1], 10)

    def test_tree_recovers_categorical_probabilities(self) -> None:
        hist = np.arange(1, 76).reshape(15, 5)
        child, full = distributions(nodes(hist))
        np.testing.assert_allclose(full, hist / hist.sum(1, keepdims=True), rtol=1.e-14)
        np.testing.assert_allclose(child[:, :3].sum(1), 1.)
        np.testing.assert_allclose(child[:, 3:].sum(1), 1.)
        labels, use = observations(np.arange(1, 6))
        self.assertEqual(use.sum(1).tolist(), [3, 3, 2, 2, 2])
        self.assertEqual(labels[:, 0].tolist(), [False, False, False, True, True])

    def test_old_threshold_does_not_score_in_child_risk(self) -> None:
        q = self.spec.p[:20].reshape(4, 5, 4)
        y = np.tile(np.arange(1, 6), (4, 1))
        a = metrics(q, y)
        q[..., 0] = .001
        b = metrics(q, y)
        for key in ("fine", "fine_nll", "fine_acc"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertGreater(np.max(np.abs(a["joint"] - b["joint"])), .01)

    def test_pair_stats_match_distinct_ordinal_pairs(self) -> None:
        rng = np.random.default_rng(3209)
        x = self.spec.x[:6]
        r, v = rng.normal(size=(6, 4)), rng.random((6, 4))
        g, b = pair_stats(x, r, v)
        check_g, check_b = np.zeros_like(g), np.zeros_like(b)
        for i in range(len(x)):
            for j in range(len(x)):
                if i == j:
                    continue
                h = np.array([1., x[i, 1:] @ x[j, 1:]])
                check_b += np.outer(r[i], r[j])[:, :, None] * h / 30
                check_g += np.outer(v[i], v[j])[:, :, None, None] * np.outer(h, h) / 30
        np.testing.assert_allclose(g, check_g, atol=1.e-14)
        np.testing.assert_allclose(b, check_b, atol=1.e-14)

    def test_rotation_and_direct_covariance(self) -> None:
        rng = np.random.default_rng(3210)
        u = rng.normal(size=12)
        d = np.sqrt(1 + u @ u)
        q = np.block([[np.array([[1 / d]]), -u[None, :] / d],
                      [u[:, None] / d, np.eye(12) - np.outer(u, u) / (d * (d + 1))]])
        np.testing.assert_allclose(q.T @ q, np.eye(13), atol=1.e-14)
        np.testing.assert_allclose(np.r_[1., u] @ q, np.r_[d, np.zeros(12)], atol=1.e-14)
        x, y = self.batch.offers, self.batch.ratings
        a, b = Student(self.spec, len(x)), Student(self.spec, len(x), direct=True)
        for i in range(8):
            a.pay(x[:, i], y[:, i], False)
            b.pay(x[:, i], y[:, i], False)
            l = np.roll(a.matrix, -a.phase, axis=1)
            np.testing.assert_allclose(a.read(), b.read(), rtol=0., atol=1.e-13)
            np.testing.assert_allclose(l @ l.transpose(0, 2, 1), b.matrix, rtol=0., atol=1.e-13)

    def test_no_answer_or_future_leakage(self) -> None:
        q = self.batch
        before, old, drift, _ = play(self.spec, q, budget=6)
        altered = replace(q, ratings=q.ratings.copy(), truth=np.full_like(q.truth, 99),
                          again_bit=q.again_bit + 10)
        altered.ratings[:, 6:] = 99
        after, later, _, _ = play(self.spec, altered, budget=6)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(old, later)
        self.assertEqual(drift, 0.)
        with self.assertRaises(ValueError):
            play(self.spec, altered, budget=7)

    def test_old_path_rejects_full_ratings(self) -> None:
        bad = replace(self.batch, old_bit=self.batch.old_bit + 2)
        with self.assertRaises(ValueError):
            play(self.spec, bad)

    def test_diagonal_child_invariance(self) -> None:
        spec = replace(self.spec, prior=covariance(self.blocks, 3, diagonal=True))
        a = play(spec, self.batch)[0]
        b = play(spec, self.batch, restart=True)[0]
        np.testing.assert_allclose(a[..., 1:], b[..., 1:], atol=1.e-13, rtol=0.)
        self.assertGreater(np.max(np.abs(a[..., 0] - b[..., 0])), .01)

    def test_user_level_weighting_and_nonattainment(self) -> None:
        y = per_user(np.array([1., 2., 0.]), np.array([20, 40, 40]))
        np.testing.assert_array_equal(y, np.ones(2))
        x = np.array([[0., .9, 0.], [.8, .8, .8], [0., .5, .3]])
        stats = reach(x, x)
        self.assertEqual(stats["common"], 2)
        self.assertEqual(stats["never"], 1)
        self.assertEqual(stats["cumulative"], [0, 1, 1])

    def test_psd_projection_even_when_singular(self) -> None:
        b = np.outer(np.arange(1, 5), np.arange(1, 5))
        c = admissible(b, np.array([9., -2., 1., 27.]))
        joint = np.block([[b, c[:, None]], [c[None], np.array([[1.]])]])
        self.assertGreater(np.linalg.eigvalsh(joint).min(), -1.e-12)
        np.testing.assert_allclose(admissible(np.zeros((4, 4)), c), 0.)

    def test_transfer_limits(self) -> None:
        student = Student(self.spec, len(self.batch.owner))
        for i in range(16):
            student.pay(self.batch.old_items[:, i], self.batch.old_bit[:, i], True)
        mapping, _ = transport(self.blocks, self.blocks[:, :, 0], 3)
        a = transfer(student, "transport", mapping)
        b = transfer(student, "carry", mapping)
        fresh = transfer(student, "transport", np.zeros_like(mapping))
        np.testing.assert_allclose(a.read(), b.read(), atol=1.e-12, rtol=0.)
        aa = a.matrix @ a.matrix.transpose(0, 2, 1)
        bb = b.matrix @ b.matrix.transpose(0, 2, 1)
        np.testing.assert_allclose(aa, bb, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(fresh.read(), 0., atol=1.e-12)
        base = predict(self.spec, fresh.read(), self.batch.quiz)
        np.testing.assert_allclose(base, self.spec.p[self.batch.quiz], atol=1.e-12, rtol=0.)

    def test_budget_indices_and_decomposition(self) -> None:
        self.assertEqual(budgets(8), (6, 8))
        self.assertEqual(budgets(4), (3, 4))
        group = self.batch
        q = play(self.spec, group)[0]
        answers = forecasts(group, self.spec, np.zeros((12, 3)), ("carry", "fresh"))
        np.testing.assert_allclose(answers["carry"], q[:, [6, 8]], atol=1.e-13)
        short = replace(group, offers=group.offers[:, :4], ratings=group.ratings[:, :4])
        got = forecasts(short, self.spec, np.zeros((12, 3)), ("carry",))
        np.testing.assert_allclose(got["carry"], q[:, [3, 4]], atol=1.e-13)
        a, b = (v[:, 0] for v in answers.values())
        cost, signal = decomposition(a, b, group.truth)
        observed = metrics(a, group.truth)["fine"] - metrics(b, group.truth)["fine"]
        np.testing.assert_allclose(cost - signal, observed, atol=1.e-14)


if __name__ == "__main__":
    unittest.main()
