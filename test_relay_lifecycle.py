"""Offline E6 tests for sample-blind growth, archive safety and recoverable decisions."""

import dataclasses
import unittest

import numpy as np

from experiments.relay_lifecycle import episode, stream
from mqr.studies.relay_lifecycle import WORDS, Relay, encode, rotation, sign


X, Y, Z = WORDS.T
A, B, C, D = Y, sign(X+Z), sign(X+Y+Z), X
WINDOW = np.tile(WORDS, (2, 1))
PANEL = np.tile(WORDS, (8, 1))


def trained(relay: Relay, targets: np.ndarray) -> dict:
    """Run a complete phase with all eight words twice in each window."""
    relay.begin()
    for _ in range(4):
        relay.predict(WINDOW)
        relay.feedback(np.tile(targets, 2))
    relay.inspect(PANEL)
    return relay.decide(np.tile(targets, 8))


class TestLifecycle(unittest.TestCase):
    def test_orthogonal_alias_and_exact_recovery(self):
        for mode in ("plus", "minus", "r45", "r60", "r75"):
            q = rotation(mode)
            np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-14)
        plus, minus = [encode(WORDS, mode) for mode in ("plus", "minus")]
        for states in (plus, minus):
            unique = np.unique(states, axis=0)
            self.assertEqual(len(unique), 6)
            hits = 0
            for h in unique:
                y = X[(states == h).all(axis=1)]
                hits += max((y == 1).sum(), (y == -1).sum())
            self.assertEqual(hits, 6)
        np.testing.assert_array_equal((plus[:, 0]-minus[:, 0])/2, D)
        self.assertEqual(len(np.unique(encode(WORDS, "r45"), axis=0)), 8)
        selected = X == Z
        for mode in ("r45", "r60", "r75"):
            q = rotation(mode)
            h = np.outer(np.trace(q)*X[selected]+Y[selected], q[:, 0])
            np.testing.assert_allclose(encode(WORDS[selected], mode), h, atol=1e-12)

    def test_recover_between_prediction_and_label(self):
        first = Relay()
        first.begin()
        for _ in range(2):
            np.testing.assert_array_equal(first.predict(WINDOW), -np.ones(16))
            first.feedback(np.tile(A, 2))
        first.predict(WINDOW)
        second = Relay.restore(first.checkpoint())
        self.assertEqual(second.checkpoint(), first.checkpoint())
        second.pending[0] *= -1
        self.assertNotEqual(second.checkpoint(), first.checkpoint())
        second = Relay.restore(first.checkpoint())
        for learner in (first, second):
            learner.feedback(np.tile(A, 2))
            learner.predict(WINDOW)
            learner.feedback(np.tile(A, 2))
            with self.assertRaises(ValueError):
                learner.inspect(np.ones((64, 3)))
            learner.inspect(PANEL)
            with self.assertRaises(RuntimeError):
                learner.inspect(PANEL)
        resumed = Relay.restore(second.checkpoint())
        self.assertEqual(first.checkpoint(), resumed.checkpoint())
        for learner in (first, resumed):
            report = learner.decide(np.tile(A, 8))
            self.assertEqual(report["op"], "readout")
            self.assertEqual(report["meter"]["teach"], 64)
            self.assertEqual(report["meter"]["monitor"], 64)
            with self.assertRaises(RuntimeError):
                learner.decide(np.tile(A, 8))
        self.assertEqual(first.checkpoint(), resumed.checkpoint())

    def test_no_label_leak_and_abort(self):
        learner = Relay()
        trained(learner, A)
        before = learner.model.score(WORDS)
        learner.begin()
        other = Relay.restore(learner.checkpoint())
        pred = learner.predict(WINDOW)
        np.testing.assert_array_equal(pred, other.predict(WINDOW))
        self.assertEqual(learner.checkpoint(), other.checkpoint())
        learner.feedback(np.tile(B, 2))
        other.feedback(-np.tile(B, 2))
        self.assertNotEqual(learner.checkpoint(), other.checkpoint())
        np.testing.assert_array_equal(learner.predict(WINDOW), other.predict(WINDOW))
        learner.model.skills[0].w[:] = -10
        with self.assertRaises(RuntimeError):
            Relay.restore(learner.checkpoint())
        learner.abort()
        np.testing.assert_array_equal(before, learner.model.score(WORDS))
        with self.assertRaises(RuntimeError):
            learner.feedback(A)

    def test_projected_shadow_and_no_negative_release(self):
        learner = Relay()
        trained(learner, A)
        initial = learner.model.score(WORDS)
        learner.begin()
        for _ in range(4):
            learner.predict(WINDOW)
            learner.feedback(np.tile(-A, 2))
            edit, = [t for t in learner.trials if t.op == "edit"]
            self.assertGreaterEqual(edit.projected, 1)
            self.assertGreaterEqual(edit.model.slack(), -1e-10)
            np.testing.assert_array_equal(sign(edit.model.score(WORDS)), A)
        learner.inspect(PANEL)
        # Exactly half of the replicas demand opposite signs for every word.
        report = learner.decide(np.repeat([1., -1.], 32))
        self.assertEqual(report["op"], "frozen")
        self.assertIsNone(report["winner"])
        np.testing.assert_array_equal(initial, learner.model.score(WORDS))
        self.assertEqual(len(learner.model.slots()), 1)

    def test_reuse_retune_grow_sleep_and_wake(self):
        learner = Relay()
        for target, operation in [(A, "readout"), (A, "continue"), (B, "retune"),
                                  (C, "readout"), (D, "grow"), (A, "reuse")]:
            row = trained(learner, target)
            self.assertEqual(row["op"], operation)
            if operation == "grow":
                self.assertEqual(row["best_small"], .75)
                self.assertEqual(row["states"], 2)
                self.assertEqual(row["active"], 2)
                self.assertEqual(len(learner.model.matrices), 2)
                self.assertFalse(np.shares_memory(*learner.model.matrices))
            np.testing.assert_array_equal(sign(learner.model.score(WORDS)), target)
            self.assertGreaterEqual(learner.model.slack(), -1e-10)
        self.assertEqual(row["sleep"], [1])
        prior = learner.model.bytes()
        with self.assertRaises(ValueError):
            learner.propose_close(0)
        review = learner.propose_close(1)
        self.assertFalse(review.passed)
        self.assertEqual(review.checked, 32)
        with self.assertRaises(ValueError):
            learner.approve(review, "reviewer")
        with self.assertRaises(ValueError):
            learner.release(dataclasses.replace(review, passed=True, reviewer="reviewer"))
        self.assertEqual(learner.model.bytes(), prior)
        self.assertEqual(trained(learner, D)["op"], "wake")
        for i, target in enumerate((A, B, C, D)):
            np.testing.assert_array_equal(sign(learner.model.score(WORDS, i)), target)

    def test_only_signed_fresh_positive_evidence_can_retire(self):
        learner = Relay("pool")
        trained(learner, A)
        review = learner.propose_close(1)
        self.assertTrue(review.passed)
        with self.assertRaises(ValueError):
            learner.release(review)
        with self.assertRaises(ValueError):
            learner.approve(review, " ")
        signed = learner.approve(review, "auditor")
        stale = Relay.restore(learner.checkpoint())
        stale.model.skills[0].w *= 1.001
        with self.assertRaises(ValueError):
            stale.release(signed)
        self.assertEqual(len(stale.model.slots()), 2)
        stale = Relay.restore(learner.checkpoint())
        stale.begin()
        with self.assertRaises(ValueError):
            stale.release(signed)
        with self.assertRaises(ValueError):
            stale.propose_close(1)
        before = learner.model.bytes()
        learner.release(signed)
        self.assertEqual(before-learner.model.bytes(), 32)
        self.assertIsNone(learner.model.matrices[1])
        np.testing.assert_array_equal(sign(learner.model.score(WORDS)), A)
        with self.assertRaises(ValueError):
            learner.release(signed)

    def test_paired_fixed_and_elastic_costs(self):
        rows = stream(46102)
        fixed, pool, elastic = (episode(rows, p) for p in ("fixed", "pool", "elastic"))
        for run in (fixed, pool, elastic):
            self.assertEqual(run["charged"], 1024)
            self.assertEqual(run["teaching"], 512)
            self.assertTrue(run["joint"])
            self.assertEqual(run["old_drop"], 0)
            self.assertGreater(run["shadow_peak"], run["optimizer_peak"])
        self.assertEqual(elastic["online"], fixed["online"])
        self.assertEqual(elastic["live_rotations"], pool["live_rotations"])
        self.assertLess(elastic["live_rotations"], fixed["live_rotations"])
        self.assertEqual(elastic["final_bytes"], fixed["final_bytes"])


if __name__ == "__main__":
    unittest.main()
