"""Synthetic, deterministic tests for E18. No dataset access required."""

import copy
import unittest

import numpy as np

from experiments.sound_go import (
    KEEP, POLICIES, Learner, Policy, acquisition, backtrack, lesson, project_threats,
    run_policy, threat,
)
from experiments.sound_go_data import encode_course
from experiments.sound_go_extra import Variant, evidence, historical_metric, rotate_step


def toy_block(seed: int) -> list:
    rng = np.random.default_rng(seed)
    rows = [(rng.normal(scale=.01, size=(15, 48)), int(rng.integers(15))) for _ in range(24)]
    return [rows[:16], rows[16:]]


class SoundGoTest(unittest.TestCase):
    def test_fisher_trace_and_constant_shift(self) -> None:
        rng = np.random.default_rng(180391)
        features = rng.normal(size=(11, 9))
        z = rng.normal(size=11)
        p = np.exp(z) / np.exp(z).sum()
        expected = features.T @ (np.diag(p) - np.outer(p, p)) @ features
        value, cov = acquisition(features, z, np.eye(9))
        self.assertAlmostEqual(value, np.trace(expected) / 9)
        np.testing.assert_allclose(cov, expected, atol=1e-12)
        less, shifted = acquisition(features + 2., z - 3., np.eye(9) + cov)
        np.testing.assert_allclose(shifted, cov, atol=1e-12)
        self.assertLess(less, value)

    def test_unpurchased_cannot_change_student(self) -> None:
        train, test = toy_block(180392)
        changed = [(x, y if i < KEEP else (y + 7) % len(x)) for i, (x, y) in enumerate(train)]
        one, other = Learner(Policy()), Learner(Policy())
        base = lesson(one, [train, test], [])
        altered = lesson(other, [changed, test], [])
        self.assertEqual(base["paid"], KEEP)
        self.assertNotEqual(base["online"], altered["online"])
        self.assertEqual(base["trajectory"], altered["trajectory"])
        np.testing.assert_array_equal(one.weight, other.weight)
        np.testing.assert_array_equal(one.precision, other.precision)
        offer = one.commit(train[-1][0], 15)
        self.assertFalse(offer.buy)
        with self.assertRaises(ValueError):
            one.learn(offer, train[-1][1])

    def test_commitment_and_first_paid_step(self) -> None:
        learner = Learner(Policy())
        x, y = toy_block(180393)[0][0]
        offer = learner.commit(x, 0)
        self.assertTrue(offer.buy)
        self.assertEqual(learner.paid, 0)
        np.testing.assert_array_equal(learner.precision, np.eye(48))
        learner.learn(offer, y)
        self.assertEqual(learner.paid, 1)
        self.assertGreater(np.linalg.norm(learner.weight), 0.)
        np.testing.assert_allclose(learner.precision, np.eye(48) + offer.covariance)
        np.testing.assert_array_equal(offer.logits, np.zeros(len(x)))

    def test_orthogonal_repair_keeps_independent_progress(self) -> None:
        weight = np.array([2., .01, 0.])
        delta = np.array([0., -.5, 1.])
        board = np.array([[0., 1., 0.], [0., 0., 0.]])
        anchors = [(board, 0)]
        fixed, rank = project_threats(weight, delta, anchors)
        conservative, halvings = backtrack(weight, delta, anchors)
        self.assertEqual(rank, 1)
        np.testing.assert_allclose(fixed, [2., .01, 1.])
        self.assertIsNone(threat(fixed, anchors))
        self.assertGreater(halvings, 0)
        self.assertLess(conservative[-1], fixed[-1])

    def test_winner_ties_and_successive_threats(self) -> None:
        w = np.array([.5, .5, 0., .1])
        anchors = [(np.eye(4), 0)]
        step = np.array([0., 1., 2., 3.])
        fixed, rank = project_threats(w, step, anchors)
        self.assertIsNone(threat(fixed, anchors))
        self.assertGreaterEqual(rank, 1)
        self.assertLessEqual(rank, len(w))
        self.assertLessEqual(np.linalg.norm(fixed - w), np.linalg.norm(step) + 1e-12)

    def test_holdout_labels_and_counterfactual_branches_do_not_teach(self) -> None:
        blocks = [toy_block(180400 + i) for i in range(5)]
        changed = [[train, [(x, (y + 1) % len(x)) for x, y in test]]
                   for train, test in blocks]
        base = run_policy(blocks, Policy(), branch=True)
        altered = run_policy(changed, Policy(), branch=False)
        self.assertEqual(len(base["fifth"]), 5)
        self.assertEqual(base["flips"], 0)
        self.assertEqual(base["fifth"][-1], base["phases"][-1])
        fresh = lesson(Learner(Policy()), blocks[-1], [])
        self.assertEqual(base["fifth"][0]["trajectory"], fresh["trajectory"])
        for original, alternative in zip(base["phases"], altered["phases"]):
            for key in ("length", "mask", "online", "retracted", "rejected"):
                self.assertEqual(original[key], alternative[key])

    def test_coupled_and_separate_priors(self) -> None:
        block = toy_block(180395)
        learner = Learner(Policy())
        result = lesson(learner, block, [])
        other = Learner(POLICIES["coupled_last"])
        replayed = lesson(other, block, [], result["mask"])
        self.assertEqual(replayed["mask"], result["mask"])
        self.assertEqual(other.weight.shape, (20,))
        student = copy.deepcopy(learner)
        student.policy = POLICIES["no_precision"]
        student.begin()
        np.testing.assert_array_equal(student.weight, learner.weight)
        np.testing.assert_array_equal(student.precision, np.eye(48))
        self.assertGreater(np.linalg.norm(student.precision - learner.precision), 0.)

    def test_queue_and_ring_agree_for_both_colors(self) -> None:
        blocks, error = encode_course([[[list(range(24))], [list(range(25))]]])
        self.assertEqual(error, 0.)
        self.assertEqual(blocks[0][0][0][0].shape[1], 48)
        self.assertEqual(blocks[0][1][0][0].shape[1], 48)

    def test_pilot_erasure_does_not_hide_behind_old_precision(self) -> None:
        learner = Variant("erased_pilot", 180401)
        learner.precision *= 100.
        learner.weight.fill(1.)
        learner.begin()
        self.assertEqual(evidence(np.zeros(10), 1), 0.)
        for i, (x, y) in enumerate(toy_block(180401)[0][:KEEP]):
            learner.learn(learner.commit(x, i), y)
            self.assertEqual(learner.cleared, i == KEEP - 1)
        np.testing.assert_array_equal(learner.precision, learner.local)
        self.assertEqual(learner.log_advantage, 0.)

    def test_knowledge_rotation_preserves_pre_guard_step_norm(self) -> None:
        history = np.diag([1., 5., 8.])
        metric = historical_metric(history)
        np.testing.assert_allclose(metric, historical_metric(100. * history))
        raw = np.array([.12, .12, .12])
        rotated = rotate_step(raw, metric)
        self.assertAlmostEqual(float(np.linalg.norm(rotated)), float(np.linalg.norm(raw)))
        self.assertGreater(rotated[0], rotated[2])
        self.assertGreater(float(raw @ rotated), 0.)

    def test_verified_anchor_filter(self) -> None:
        learner = Variant("verified", 180402)
        x = np.eye(48)
        learner.weight[2] = 1.
        learner.save([(x, 1)])
        self.assertEqual(len(learner.anchors), 0)
        learner.save([(x, 2)])
        self.assertEqual(len(learner.anchors), 1)
        self.assertEqual(learner.anchors[0][1], 2)


if __name__ == "__main__":
    unittest.main()

