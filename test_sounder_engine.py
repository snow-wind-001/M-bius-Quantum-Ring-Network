"""Synthetic E26 tests. No external weights, engine, data cache or network needed."""
from __future__ import annotations

import itertools
import unittest

import numpy as np

from experiments.sounder_engine import SEEDS, curriculum, message, request
from experiments.sounder_engine_score import coefficients, hit_times
from mqr.studies.shoal_loop import TEXTS
from mqr.studies.sounder_engine import (
    SHADOW, Account, Sign, Source, Student, agreements, transfer,
)


def teach(s: Student, u: int, point: int, desired: int = 1) -> tuple:
    key = np.eye(8)[point]
    event = s.offer(u, (u,point), key, .98)
    s.settle(bool(event[0]==desired) if event[1] else None)
    return event


def train_agent(mode: str) -> Student:
    s = Student(mode)
    for j in range(7):
        teach(s, 0, j)
    return s


class Sounder(unittest.TestCase):
    def test_roles_curriculum_and_reserved_corpus(self) -> None:
        blind = set(t for row in TEXTS[:8] for t in row)
        for seed in SEEDS:
            roles, stream = curriculum(seed)
            self.assertEqual(len(stream), 40)
            self.assertEqual(len(set(stream[i][0] for i in range(30, 40))), 5)
            self.assertEqual(len(set(r['batch'] for r in roles)), 5)
            self.assertCountEqual([r['kind'] for r in roles],
                                  ['shared']*3+['weak','independent'])
            base = np.array(next(r['bits'] for r in roles if r['kind']=='shared'))
            for i, role in enumerate(roles):
                diff = int(sum(np.not_equal(base, role['bits'])))
                if role['kind']=='shared':
                    self.assertIn(diff,(0,8))
                if role['kind']=='weak':
                    self.assertIn(diff,(2,6))
                self.assertCountEqual([k for u,k in stream if u==i], list(range(7))+[0])
                for j in range(8):
                    self.assertFalse(set(message(j, role['batch'])) & blind)
            for i in range(31, 40, 2):
                user = stream[i][0]
                self.assertEqual(request(roles,stream,i), request(roles, stream, 6*user))

    def test_guard_waits_then_checks_the_next_request(self) -> None:
        s = train_agent('guard')
        for j in range(4):
            self.assertTrue(teach(s, 1, j, 0)[1])
        first = teach(s, 1, 4, 0)
        second = teach(s, 1, 5, 0)
        self.assertEqual(first[0:2], (0, False))
        self.assertEqual(first[3], 4)
        self.assertTrue(second[1] and second[4])
        self.assertEqual(len(s.users[1].paid), 5)
        self.assertEqual(s.fee, 12)

    def test_direct_reuse_is_an_actual_strong_budget_control(self) -> None:
        s = train_agent('reuse')
        self.assertTrue(teach(s, 1, 2)[1])
        proposal = teach(s, 1, 3)
        self.assertEqual(proposal[:2], (1,False))
        self.assertEqual(len(s.users[1].paid), 1)
        self.assertEqual(len(s.users[1].archive.tags), 2)

    def test_inconsistent_observations_block_uniform_transfer(self) -> None:
        for name in ('guard','four'):
            s = train_agent(name)
            for j in range(4):
                teach(s, 1, j, int(j!=3))
            self.assertTrue(teach(s,1,5)[1])
            self.assertTrue(teach(s,1,6)[1])

    def test_conflicting_source_veto_and_mandatory_count(self) -> None:
        keys = np.eye(5)
        a = Source(keys, np.full(5,.9))
        b = Source(keys, np.array([.85,.85,.85,.85,-.85]))
        signals = [Sign(keys[j],.9) for j in range(4)]
        evidence = agreements(signals, [a, b])
        self.assertTrue(transfer(keys[4], evidence, 'four')[1])
        self.assertFalse(transfer(keys[4], evidence, 'guard')[1])
        self.assertFalse(transfer(keys[4], agreements(signals[:3], [a]), 'guard')[1])

    def test_repeated_matches_count_once_and_low_confidence_buys(self) -> None:
        x = np.eye(5)
        s = Source(x, np.array([.95,.95,.95,.95,.43]))
        paired = agreements([Sign(x[0],.8)]*5, [s])
        self.assertEqual(len(paired[0][1]), 1)
        paid = [Sign(t,.78) for t in x[:4]]
        record = agreements(paid,[s])
        self.assertFalse(transfer(x[4], record, 'guard')[1])
        self.assertTrue(transfer(x[4], record, 'four')[1])

    def test_user_prefix_is_frozen_while_other_people_keep_learning(self) -> None:
        s = train_agent('guard')
        for j in range(4):
            teach(s, 1, j)
        before = s.predict(1, np.eye(8))
        for j in range(6):
            teach(s, 2, j, 0)
        teach(s, 0, 7)
        np.testing.assert_array_equal(s.predict(1,np.eye(8)), before)
        self.assertEqual(len(s.users[1].sources[0].signs),7)
        old = s.users[1].archive.read((1, 0))
        former = s.fee
        teach(s, 1, 6)
        self.assertFalse(teach(s,1,0)[1])
        self.assertEqual(s.fee, former)
        self.assertAlmostEqual(old, s.users[1].archive.read((1,0)), places=14)

    def test_unpaid_commitment_is_not_a_label(self) -> None:
        s = Student('matched')
        with self.assertRaises(ValueError):
            s.settle(True)
        with self.assertRaises(ValueError):
            s.offer(0, (1,2), np.eye(2)[0], .8)
        prediction = s.offer(0,(1,2), np.eye(2)[0], .8, False)
        self.assertFalse(prediction[1])
        with self.assertRaises(ValueError):
            s.settle(False)
        with self.assertRaises(ValueError):
            s.offer(0,(1,2),np.eye(2)[0],.7,True)
        s.settle(None)
        self.assertFalse(s.users[0].paid)
        self.assertEqual(s.fee,0)
        self.assertEqual(s.users[0].archive.read((1,2)),0.)

    def test_exact_tie_is_not_broken_by_other_writes(self) -> None:
        s = Student('matched')
        for i in range(7):
            s.offer(0,(i,),np.eye(8)[i],.9-.03*i,i!=2)
            s.settle(None if i==2 else bool(i%2))
        self.assertEqual(s.users[0].zero_mask, 1 << 2)
        self.assertEqual(s.users[0].read((2,)),0.)
        self.assertEqual(s.offer(0,(2,),np.eye(8)[2],.93,False)[:3],(0,False,0.))
        s.settle(None)

    def test_exact_independent_false_agreement_probability(self) -> None:
        for k in range(1,8):
            patterns = list(itertools.product((1,-1), repeat=k))
            uniform = sum(len(set(t))==1 for t in patterns)
            self.assertEqual(uniform/len(patterns), 2.**(1-k))

    def test_threshold_failures_and_loss_of_earlier_success(self) -> None:
        v = np.zeros((3,8))
        v[0,2:]=.8
        v[0,5]=.79
        v[1,4]=.87
        first, stable = hit_times(v)
        np.testing.assert_array_equal(first,[2,4,8])
        np.testing.assert_array_equal(stable,[6,8,8])

    def test_exam_identity_for_both_tie_conventions(self) -> None:
        rng = np.random.default_rng(26015)
        signs = rng.choice([1.,-1.], (3,5,32))
        directions = rng.choice([1.,-1.,0.], (3,5,8,32))
        topics = rng.random(signs.shape)>.3
        coeffs = coefficients(directions, signs, topics)
        vote = np.array([.5,.5,.2,.7,.85,.4])
        expected = np.array([0.,1.,1.,1.,0.,1.])
        point = np.stack([np.sign(vote-.5)*(expected-.5), .5-expected,
                          (.5-expected)*(vote==.5)],1).mean(0)
        answer = signs[:, :, None, :, None]*(expected-.5)>0.
        choices = directions[...,None]*(vote-.5)>0.
        rate = (choices==answer).mean(-1)
        means = (rate*topics[:,:,None,:]).sum(-1)/topics.sum(-1)[:,:,None]
        np.testing.assert_allclose(means, .5+coeffs@point, atol=1.e-14, rtol=0.)
        final = coefficients(directions[:,:,7],signs,topics)
        np.testing.assert_allclose(final,coeffs[:,:,7],atol=1.e-14,rtol=0.)


if __name__=='__main__':
    unittest.main()
