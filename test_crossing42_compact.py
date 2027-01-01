"""E42D. Deterministic offline checks of archive-only transfer and guarded recall."""
from __future__ import annotations

import unittest

import numpy as np

from mqr.studies.crossing42_compact import BASIS, Compact, Q, packet
from mqr.studies.crossing42_student import Student


class CompactChecks(unittest.TestCase):
    def test_reconstruction_and_geometry(self):
        np.testing.assert_allclose(Q.T @ Q, np.eye(6), atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(BASIS @ BASIS.T, np.eye(6), atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(np.linalg.matrix_power(Q, 6), -np.eye(6), atol=2.e-15, rtol=0.)
        p = np.arange(1, 7)/21.
        normal = np.array([.125, -.5, .25])
        decoded = packet(np.r_[p[:5], normal])
        np.testing.assert_allclose(decoded, np.r_[p,normal,normal @ (p[:3]-p[3:])],
                                   atol=1.e-15, rtol=0.)
        for bad in (np.ones(8), np.full(8, np.nan), np.zeros(7)):
            with self.assertRaises(ValueError):
                packet(bad)

    def test_compact_matches_both_addresses_at_every_transition(self):
        rng = np.random.default_rng(421)
        original = Student()
        ring, table = Compact(), Compact(direct=True)
        players = (original, ring, table)
        for j in range(13):
            key = str(j % 3)
            for s in players:
                s.begin(key)
            for _ in range(3):
                x = rng.uniform(-.6, .6, (16, 3))
                points = rng.choice(100, 16, replace=False).tolist()
                results = [s.choose(x, points) for s in players]
                for other in results[1:]:
                    self.assertEqual(results[0][:3], other[:3])
                    self.assertAlmostEqual(results[0][-1], other[-1], places=11)
                if results[0][2]:
                    a, b = results[0][0]
                    reply = int(rng.integers(2))
                    for s in players:
                        s.update(x[b]-x[a], reply)
                for s in (ring, table):
                    np.testing.assert_allclose(s.post, original.post, atol=1.e-12, rtol=0.)
                    for i in range(j):
                        np.testing.assert_allclose(s.recall(i), original.recall(i), atol=1.e-11, rtol=0.)
            for s in players:
                s.seal()
            for s in (ring, table):
                self.assertFalse(hasattr(s, 'shared'))
                self.assertFalse(hasattr(s, 'post'))
                self.assertFalse(hasattr(s, 'cards'))
                self.assertTrue(all(type(v) is int for v in s.latest.values()))
                self.assertEqual(s.memory(), 384*(j//6+1))
                for i in range(j+1):
                    np.testing.assert_allclose(s.read(i), original.read(i), atol=1.e-12, rtol=0.)

    def test_new_lesson_uses_archived_marginal_only(self):
        rng = np.random.default_rng(42)
        full, cut = Compact(), Compact(inherit=False)
        for learner in (full, cut):
            learner.begin('a')
            for _ in range(4):
                learner.update(np.array([1., 0., .1]), 1)
            learner.seal()
        for _ in range(7):
            d = rng.uniform(-1., 1., 3)
            for learner in (full, cut):
                learner.begin('b')
                learner.update(d, 0)
                learner.seal()
        restored = full.read(0)
        first = restored[:3] + restored[3:6]
        for learner in (full, cut):
            learner.begin('a')
            np.testing.assert_array_equal(learner.p, np.zeros(3))
        np.testing.assert_array_equal(full.post[:3], .5*first)
        np.testing.assert_array_equal(cut.post[:3], np.full(3, 1./6))
        for learner in (full, cut):
            learner.update(np.array([.5, .1, -.8]), 0)
        self.assertGreater(np.linalg.norm(full.post-cut.post), .1)

    def test_signed_response_to_first_observation(self):
        student = Compact()
        student.begin('x')
        for _ in range(4):
            student.update(np.array([.75, -.1, 0.]), 1)
        student.seal()
        prior = student.distribution('x')
        student.begin('x')
        gap = np.array([-.2, .05, .6])
        student.update(gap, 0)
        expected = .997*prior*.94*np.tanh(-6.*gap)
        np.testing.assert_allclose(student.p, expected, atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(student.distribution('x'), .997*prior+.001,
                                   atol=1.e-15, rtol=0.)

    def test_no_separate_probability_cache(self):
        first, second = Compact(), Compact()
        for learner, coord in ((first, 0), (second, 1)):
            learner.begin('same')
            for _ in range(3):
                learner.update(np.eye(3)[coord], 1)
            learner.seal()
        self.assertEqual(int(first.distribution('same').argmax()), 0)
        first.blocks[:] = [block.copy() for block in second.blocks]
        first.begin('same')
        self.assertEqual(int(first.distribution('same').argmax()), 1)

    def test_zero_margin_and_real_clipping(self):
        zero = Compact()
        zero.begin('a')
        zero.update(np.zeros(3), 0)
        zero.seal()
        self.assertEqual(zero.checked, 0)
        self.assertEqual(zero.read(0)[9], 0.)
        rng = np.random.default_rng(123)
        student = Compact()
        for _ in range(9):
            student.begin('a')
            for _ in range(3):
                student.update(rng.uniform(-1., 1., 3), 1)
                for j in range(len(student.aliases)):
                    row = student.read(j)
                    self.assertGreaterEqual(student.recall(j) @ row[6:9], .75*row[9]-1.e-11)
            student.seal()
        self.assertGreater(student.clips, 0)
        self.assertAlmostEqual(student.minimum, .75, places=12)

    def test_wrong_state_and_missing_payment(self):
        student = Compact()
        with self.assertRaises(IndexError):
            student.read(0)
        student.begin('a')
        with self.assertRaises(ValueError):
            student.seal()
        with self.assertRaises(ValueError):
            student.begin('b')
        with self.assertRaises(ValueError):
            student.update(np.ones(4), 1)
        self.assertFalse(student.blocks)


if __name__ == '__main__':
    unittest.main()
