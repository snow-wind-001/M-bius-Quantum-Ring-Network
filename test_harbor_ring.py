"""Deterministic E34 tests, no external files or network."""

from itertools import combinations
import unittest

import numpy as np

from analysis.harbor_ring_bound import bounds
from analysis.reef_memory_check import WITNESS, certificate
from experiments.harbor_ring import TABLE, teacher
from experiments.tidal_orth_games import games, play
from mqr.studies.harbor_ring import (
    ALL, ARMS, INCREMENTS, History, Student, matrix, successes,
)


class TestCode(unittest.TestCase):
    def test_isometry(self) -> None:
        for i in range(6):
            for white in (True,False):
                q = matrix(i,white)
                np.testing.assert_allclose(q.T@q,np.eye(2),rtol=0,atol=2.e-15)
                self.assertAlmostEqual(np.linalg.det(q),-1. if white else 1.)

    def test_noncommuting(self) -> None:
        r,f = matrix(1,False),matrix(1,True)
        np.testing.assert_allclose(f@r@f,r.T,atol=1.e-15)
        self.assertGreater(np.linalg.norm(r@f-f@r),.5)

    def test_identical_endings_all_phases(self) -> None:
        """Witness construction simultaneously covers any specified 6-tuple of residues."""
        perms = {}
        for plus in combinations(range(6),3):
            k = (2*sum(INCREMENTS[i] for i in plus)-sum(INCREMENTS))%17
            perms[k] = [v for p in zip(plus,sorted(set(range(6))-set(plus))) for v in p]
        self.assertEqual(len(perms),17)
        originals = sorted(WITNESS[:72:2])
        menu = certificate()['menu']
        ending = play(np.asarray(WITNESS),menu)
        bank = History(ARMS['full'])
        for z in range(17):
            goal = [(z+5*k)%17 for k in range(6)]
            row = list(WITNESS)
            row[:72:2] = [originals[6*k+i] for k,d in enumerate(goal) for i in perms[d]]
            row[1:72:2] = sorted(row[1:72:2])
            self.assertEqual(play(row,menu),ending)
            bank.read(row,TABLE)
            self.assertEqual([bank.phase(k) for k in range(6)],goal)

    def test_heldout_against_direct_count(self) -> None:
        r = games(np.random.default_rng(34119),64)
        expected = teacher(r)
        for mode in ('full','packed_full'):
            bank = History(ARMS[mode])
            for row,answer in zip(r.tolist(),expected,strict=True):
                bank.read(row,TABLE)
                self.assertEqual([bank.phase(k) for k in range(7)],answer.tolist())
            self.assertEqual(bank.bytes,24 if mode=='full' else 4)
            self.assertEqual(bank.steps,72*64)

    def test_information_bound(self) -> None:
        result = bounds()
        self.assertAlmostEqual(result['with_lane_schedule'],.6306849436969262)
        self.assertEqual(result['min_bits'],25)
        self.assertEqual(result['states'],17**6)

    def test_all_translates_separated(self) -> None:
        for d in range(17):
            self.assertEqual(successes(1<<d)[d],17)
            self.assertEqual(max(v for j,v in enumerate(successes(1<<d)) if j!=d),15)


class TestLearner(unittest.TestCase):
    def test_allocation_after_action(self) -> None:
        student = Student(ARMS['grow'])
        self.assertEqual(student.offer((2,6),4),(0,False,0))
        self.assertEqual(student.history.live,0)
        student.settle(None)
        self.assertEqual(student.history.live,4)
        self.assertEqual(student.history.bytes,4)
        self.assertEqual(student.held,0)
        self.assertFalse(student.history.enroll(2))

    def test_no_unasked_or_duplicate_receipts(self) -> None:
        student = Student(ARMS['grow'])
        student.offer((0,6),0)
        with self.assertRaises(ValueError):
            student.settle(True)
        with self.assertRaises(RuntimeError):
            student.offer((0,6),0)
        student.settle(None)
        with self.assertRaises(RuntimeError):
            student.settle(None)

    def test_no_future_registration(self) -> None:
        student = Student(ARMS['grow'])
        student.history.enroll(1)
        student.history.read(WITNESS,TABLE)
        self.assertEqual(student.history.steps,12)
        self.assertEqual(student.history.shadow,12)
        self.assertEqual(student.history.phase(2),0)
        self.assertEqual(student.start((3,1)),ALL)
        self.assertEqual(student.version,{})

    def test_priors_are_read_only(self) -> None:
        for mode in ('reset','grow'):
            s = Student(ARMS[mode])
            s.version = {(1,6):1<<7,(4,6):1<<9}
            self.assertEqual(s.start((1,4)),ALL if mode=='reset' else 1<<15)
            self.assertNotIn((1,4),s.version)

    def test_paid_exception_local_only(self) -> None:
        s = Student(ARMS['full'])
        s.history.read(WITNESS,TABLE)
        s.version = {(0,6):1,(1,6):1}
        a = s.history.phase(0)-s.history.phase(1)
        self.assertEqual(s.offer((0,1),(-a)%17),(1,True,1))
        self.assertEqual(s.settle(False),1)
        self.assertEqual(s.version[0,6],1)
        self.assertEqual(s.version[1,6],1)
        self.assertFalse(s.version[0,1]&1)

    def test_cadence(self) -> None:
        s = Student(ARMS['full'])
        s.version[2,6] = 1<<4
        for i in range(18):
            s.history.read(WITNESS,TABLE)
            _,buy,probe = s.offer((2,6),i%17)
            self.assertEqual(buy,i%8==0)
            self.assertEqual(probe,int(buy))
            s.settle(True if buy else None)
            self.assertEqual(s.version[2,6],1<<4)

    def test_unknown_offset_cannot_be_excluded(self) -> None:
        for d in range(17):
            s = Student(ARMS['full'])
            for cue in range(17):
                s.history.read(WITNESS,TABLE)
                label = (s.history.phase(4)+cue+d)%17<8
                action,buy,_ = s.offer((4,6),cue)
                s.settle(label==action if buy else None)
                self.assertTrue(s.version[4,6]&(1<<d))
            self.assertEqual(s.version[4,6],1<<d)
            self.assertEqual(s.held,1<<4)


if __name__=='__main__':
    unittest.main()
