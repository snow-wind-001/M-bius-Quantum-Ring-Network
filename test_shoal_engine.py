"""E25. Synthetic CPU-only tests for billing, exchangeability and protected signs."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.shoal_engine import SEEDS, course, message, scenario
from experiments.shoal_engine_score import threshold
from mqr.studies.shoal_engine import CODE, Receipt, Record, Student, encode, nearest


def key(i: int) -> np.ndarray:
    z = np.zeros(1024)
    z[i] = 1.
    return z


def teach(s: Student, idx: int, reply: int, prob: float = .95) -> None:
    s.start_request(('x', str(idx)), key(idx))
    choice, ask = s.offer(prob)
    if not ask:
        raise AssertionError('expected purchase')
    s.settle(bool(reply == choice))
    s.end_request()


class TestShoal(unittest.TestCase):
    def test_blind_separation_and_returns(self) -> None:
        blind = set(x for k in range(8) for x in message(k, 4))
        for seed in SEEDS:
            roles = course(seed)
            self.assertEqual(sum(r['mode']==0 for r in roles), 1)
            self.assertEqual(len(set(r['batch'] for r in roles)), 4)
            seen = set()
            for idx in range(18):
                old, user, j, text, bit = scenario(roles, idx)
                self.assertFalse(old)
                self.assertEqual((user, j), divmod(idx, 6))
                self.assertFalse(set(text)&blind)
                self.assertFalse(set(text)&seen)
                self.assertIn(bit, (0, 1))
                seen.update(text)
            for k in (0, 1):
                self.assertEqual(scenario(roles, 18+k)[1:], scenario(roles, k*6)[1:])

    def test_orthogonal_archive_protects_all_signs(self) -> None:
        np.testing.assert_allclose(CODE @ CODE.T, np.eye(8), atol=1.e-15, rtol=0.)
        reg = Record()
        labels = np.random.default_rng(25100).uniform(-1., 1., 8)
        for i, label in enumerate(labels):
            reg.write((str(i), 'A'), label)
        recovered = [reg.read((str(j), 'A')) for j in range(8)]
        np.testing.assert_allclose(recovered, labels, atol=1.e-15, rtol=0.)
        with self.assertRaises(ValueError):
            reg.write(('0', 'A'), 1.)

    def test_semantic_key_uses_both_cues_without_topic_id(self) -> None:
        keys = dict(x=key(0), y=key(1))
        z = encode(('x', 'y'), keys)
        self.assertAlmostEqual(z @ keys['y'], 1./np.sqrt(2.))
        np.testing.assert_array_equal(z, encode(('y', 'x'), keys))
        distractor = Receipt(key(8), -.93, 0.)
        target = Receipt(key(1), .90, 0.)
        self.assertAlmostEqual(nearest(z, [distractor, target])[1], .9)

    def test_two_votes_share_one_sign(self) -> None:
        s = Student('joint')
        s.enter(0)
        s.start_request(('T', '中'), key(1))
        for p, truth in ((.75, 1), (.80, 0)):
            move, ask = s.offer(p)
            self.assertTrue(ask)
            s.settle(bool(move==truth))
        self.assertAlmostEqual(s.value, (.75*.2-.25*.8)/(.75*.2+.25*.8))
        s.end_request()
        self.assertEqual(len(s.receipts), 1)
        self.assertEqual(s.paid, 2)

    def test_joint_marginalization_matches_explicit_constants(self) -> None:
        s = Student('joint')
        s.enter(1)
        r = [Receipt(key(4), -.8, -.85), Receipt(key(6), .7, -.63)]
        pos = .4*(1.+.8*.85)*(1.-.7*.63)
        neg = .4*(1.-.8*.85)*(1.+.7*.63)
        self.assertAlmostEqual(s.polarity(r), (pos-neg)/(pos+neg+.2))

    def test_learner_skips_unpaid_signs_when_exporting(self) -> None:
        s = Student('joint')
        s.enter(-1)
        for i in range(3):
            teach(s, i, 1, .98)
        s.leave()
        s.enter(0)
        teach(s, 0, 0, .98)
        self.assertLess(s.start_request(('x', '1'), key(1)), -.5)
        self.assertEqual(s.offer(.8), (0, False))
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(None)
        s.end_request()
        self.assertEqual(len(s.receipts), 1)
        s.leave()
        self.assertEqual(len(s.library), 3)
        self.assertEqual(s.revisit(0, ('x', '1'), .8), (0, False))

    def test_transfer_requires_paid_evidence_from_somebody_else(self) -> None:
        s = Student('late')
        with self.assertRaises(ValueError):
            s.enter(-1)
        s.enter(0)
        for i in range(3):
            teach(s, i, 1)
        s.leave()
        self.assertEqual(len(s.library), 3)
        s.enter(1)
        self.assertEqual(s.predict(key(1)), 0.)
        teach(s, 0, 0)
        self.assertLess(s.predict(key(1)), 0.)

    def test_optional_purchases_and_commitment_order(self) -> None:
        s = Student('matched')
        s.enter(1)
        s.start_request(('demo', '测试'), key(2))
        with self.assertRaises(ValueError):
            s.settle(True)
        with self.assertRaises(ValueError):
            s.offer(.95)
        s.offer(.85, True)
        with self.assertRaises(ValueError):
            s.settle(None)
        with self.assertRaises(ValueError):
            s.offer(.80, True)
        s.settle(True)
        s.end_request()
        s.leave()
        self.assertEqual(len(s.library), 0)

    def test_unseen_phrasing_preserved_when_later_user_appends(self) -> None:
        s = Student('joint')
        s.enter(-1)
        for i in range(3):
            teach(s, i, 1)
        s.leave()
        s.enter(0)
        teach(s, 1, 0)
        query = .8*key(2)+.6*key(4)
        prediction = s.predict(query)
        self.assertLess(prediction, 0.)
        s.leave()
        s.library.append(Receipt(query, 1., 0.))
        self.assertEqual(s.frozen_query(0, query), prediction)

    def test_censoring_and_criterion_losses(self) -> None:
        curves = np.zeros((3, 13))
        curves[0, 0] = curves[0, 3:] = .8
        curves[1, 4] = 1.
        first, stable = threshold(curves)
        np.testing.assert_array_equal(first, [0, 4, 13])
        np.testing.assert_array_equal(stable, [3, 13, 13])

    def test_exam_ties_have_finite_sample_correction(self) -> None:
        rng = np.random.default_rng(2505)
        votes, target = rng.random(26), rng.integers(2, size=26)
        votes[:4] = .5
        for desired in (1., -1.):
            for chosen in (1., 0., -1.):
                hits = ((chosen*(votes-.5)>0) == (target^int(desired<0))).mean()
                directional = desired*chosen*np.sign(votes-.5)*(target-.5)
                first = desired*(.5-target)*((votes==.5)|(chosen==0))
                self.assertAlmostEqual(hits, .5+float(np.mean(directional+first)))


if __name__ == '__main__':
    unittest.main()
