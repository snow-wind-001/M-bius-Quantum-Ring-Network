"""Synthetic tests only for E33. No network calls, checkpoint or user records required."""
import json
import unittest

import numpy as np

from analysis.prism_real_check import centered, cues
from experiments.prism_real import interval, reached
from experiments.prism_real_source import FIELDS, allocate, clean, corpus
from mqr.studies.prism_real import CODES, Memory, Online, basis_of, fit_binary, replay


def sample() -> tuple:
    rng = np.random.default_rng(3389)
    x = rng.normal(size=(72, 24))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.tile([0, 1], 36)
    y[48:] = np.tile([0, 1, 0, 2], 6)
    ids = np.arange(72)
    split = [(ids[:16], ids[16:24]), (ids[24:40], ids[40:48]), (ids[48:56], ids[56:])]
    return x, y, split


class TestPrism(unittest.TestCase):
    def test_signed_composition(self) -> None:
        # With orthonormal, balanced examples the shared time vector cancels exactly.
        a = fit_binary(np.eye(3)[[0, 1]], np.array([0, 1])).m
        b = fit_binary(np.eye(3)[[1, 2]], np.array([0, 1])).m
        np.testing.assert_allclose((a + b) / 2, [.25, 0., -.25], atol=1.e-14)

    def test_filter_identity(self) -> None:
        rng = np.random.default_rng(3391)
        q = basis_of(rng.normal(size=(2, 12)))
        prior = np.eye(12) - .5 * q.T @ q
        mean = rng.normal(size=12)
        h = Online(mean, q)
        x = rng.normal(size=(10, 12))
        y = 2 * (np.arange(10) % 2) - 1
        for k, (a, b) in enumerate(zip(x, y), 1):
            h.update(a, b)
            gram = np.linalg.inv(prior) + x[:k].T @ x[:k]
            ref = np.linalg.solve(gram, np.linalg.solve(prior, mean) + x[:k].T @ y[:k])
            np.testing.assert_allclose(h.m, ref, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(np.eye(12) - h.u.T @ h.u, np.linalg.inv(gram), atol=1.e-12)

    def test_degenerate_skills(self) -> None:
        q = basis_of(np.ones((2, 8)))
        self.assertEqual(q.shape, (1, 8))
        with self.assertRaises(ValueError):
            Online(np.zeros(8)).update(np.ones(8), 0.)

    def test_locked_addresses(self) -> None:
        np.testing.assert_array_equal(CODES.T @ CODES, np.eye(4))
        s = Memory(5)
        with self.assertRaises(ValueError):
            s.read(2)
        for k in (2, 3, 0, 1):
            s.write(k, np.arange(5) + k)
            np.testing.assert_allclose(s.read(2), np.arange(5) + 2)
        with self.assertRaises(ValueError):
            s.write(3, np.zeros(5))

    def test_future_labels_and_sealed_readout(self) -> None:
        x, y, lesson = sample()
        expected = replay(x, y, lesson, "transfer", 0)
        for _, ids in lesson:
            y[ids] = 99
        y[lesson[2][0][4:]] = 99
        partial = replay(x, y, lesson, "transfer", 0, paid=4)
        np.testing.assert_array_equal(partial.target, expected.target[:5])
        np.testing.assert_array_equal(partial.direction, expected.direction[:5])
        self.assertLess(partial.worst_drift, 1.e-13)
        self.assertEqual(partial.updates, 38)
        with self.assertRaises(ValueError):
            replay(x, y, lesson, "transfer", 0, paid=5)

    def test_direction_has_no_initial_labels(self) -> None:
        x, y, lesson = sample()
        expected = replay(x, y, lesson, "fresh", 0)
        for mode in ("mean", "anchors"):
            got = replay(x, y, lesson, mode, 0)
            np.testing.assert_array_equal(got.direction, expected.direction)
        a, b = [replay(x, y, lesson, k, 0) for k in ("transfer", "direct")]
        np.testing.assert_array_equal(a.target, b.target)
        np.testing.assert_array_equal(a.direction, b.direction)

    def test_unique_dialogues_and_inputs(self) -> None:
        rows = []
        for i in range(8):
            rows.append(dict(conversation_id=i // 2, utterances=[
                dict(speaker="ASSISTANT", text="same"),
                dict(speaker="USER", text="Option " + str(i), segments=[
                    dict(annotations=[dict(name=FIELDS[0][0])])])]))
        cand = corpus(json.dumps(rows).encode())
        selected, _ = allocate(cand, 1)
        self.assertEqual(len(selected[0, 0]), 1)
        self.assertEqual(clean("   121 book  "), "<n> book")
        rows[0]["utterances"][1]["segments"][0]["annotations"].append(dict(name=FIELDS[0][1]))
        self.assertEqual(len(corpus(json.dumps(rows).encode())), 7)

    def test_conditional_contrast(self) -> None:
        a = np.eye(2)
        prior = np.zeros(2)
        np.testing.assert_allclose(centered(a, np.zeros(2), a, prior, None), 0.)
        d = centered(a, np.array([0, 1]), a, prior, None)
        np.testing.assert_allclose(d, [1 / 3, -1 / 3])
        self.assertEqual(cues("pickup and destination"), 0)
        self.assertEqual(cues("destination?"), 2)

    def test_intervals_keep_never_attained(self) -> None:
        v = np.array([[.4, .5, .9], [.5, .6, .7]])
        r = reached(v, v)
        self.assertEqual(r["never_common"], 1)
        self.assertEqual(r["common"], [0, 0, 1])
        self.assertEqual(interval(np.zeros(16), np.arange(16)[None]), [0., 0., 0.])


if __name__ == "__main__":
    unittest.main()
