"""Offline tests of admission, numerical protection, recovery and billing."""
import unittest

import numpy as np

from mqr.studies.delta_scale import Blocks, Counts, Learner, act, key_vector, posterior

UNIT = np.eye(64)


def evidence(i: int) -> Counts:
    a = Counts()
    a.wins[np.arange(8),(np.arange(8)+i)%8] = i%4+1
    return a


def setup_trial(student: Learner, key: np.ndarray, name: str) -> None:
    student.start(name,key)
    for position in [1]*7+[98]:
        student.delay.push(position)


def pay(student: Learner) -> bool:
    choice = student.offer(0,False,(0,99))
    return student.settle(choice.choice==1)


class Protection(unittest.TestCase):
    def test_null_information_does_not_expand(self):
        student = Learner()
        student.start('never',UNIT[0])
        for _ in range(8):
            student.delay.push(1)
        for _ in range(96):
            observed = student.offer(0,False,(0,99))
            self.assertTrue(observed.buy)
            student.settle(True)
        self.assertAlmostEqual(student.log_ratio,0.,places=12)
        self.assertEqual((len(student.bank.blocks),student.testing,student.paid),(0,96,96))
        student.start('another',UNIT[1])
        self.assertEqual(student.trial.wins.sum(),0)

    def test_no_premature_evidence(self):
        student = Learner()
        setup_trial(student,UNIT[0],'pending')
        v = student.offer(0,False,(0,99))
        self.assertTrue(v.buy)
        for op in (lambda: student.settle(None),lambda: student.start('new',UNIT[1]),
                   lambda: student.settle(1),lambda: student.offer(0,False,(0,99))):
            with self.assertRaises(ValueError):
                op()
        self.assertEqual((student.paid,student.gain,student.log_ratio),(0,0,0.))
        self.assertIs(student.pending,v)
        student.settle(False)
        self.assertEqual(student.paid,1)
        self.assertEqual(student.trial.wins[0].sum(),1)
        self.assertFalse(student.bank.locations)

    def test_martingale_prediction_and_gain(self):
        student = Learner()
        setup_trial(student,UNIT[0],'skill')
        for n in range(1,20):
            accepted = pay(student)
            num = (.94**n+7*.06**n)/8
            den = (.06+.88/8)**n
            self.assertAlmostEqual(np.exp(student.log_ratio),num/den,places=10)
            self.assertEqual(accepted,num/den>=64 and student.gain>=2)
            if accepted:
                break
        self.assertTrue(accepted)
        self.assertEqual(student.paid,n)
        self.assertEqual(student.bank.stats['skill'].visits[0],n)
        self.assertEqual(student.bank.stats['skill'].wins[0,0],n)
        self.assertTrue(student.bank.read()[0,0]>.99)
        self.assertIsNone(student.trial)
        self.assertIsNone(student.key)

    def test_excess_capacity_is_atomic(self):
        p = Learner(max_blocks=1)
        setup_trial(p,UNIT[0],'x')
        for _ in range(16):
            if pay(p):
                break
        self.assertEqual(len(p.bank.blocks),1)
        setup_trial(p,UNIT[0],'same-key')
        old = p.bank.read().copy()
        with self.assertRaises(ValueError):
            for _ in range(16):
                pay(p)
        self.assertIsNotNone(p.pending)
        self.assertEqual(list(p.bank.locations),['x'])
        self.assertEqual(p.bank.name,'x')
        np.testing.assert_array_equal(p.bank.read(),old)
        saved = p.paid,p.log_ratio,p.gain
        with self.assertRaises(ValueError):
            p.settle(False)
        self.assertEqual(saved,(p.paid,p.log_ratio,p.gain))

    def test_eight_byte_counter_responses(self):
        x = np.random.default_rng(20822).integers(100000,100010,(7,8,8))
        prob = posterior(x)
        np.testing.assert_allclose(prob.sum(-1),1.,atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(prob,posterior(x-100000),atol=1.e-14,rtol=0.)
        self.assertEqual(act(.5,1),(0,True))
        self.assertEqual(act(.96,1),(1,False))
        self.assertEqual(act(.04,8),(0,True))

    def test_block_boundary_and_finite_protection(self):
        p = Blocks()
        for i in range(65):
            p.accept(str(i),UNIT[i%64],evidence(i))
        self.assertEqual([len(b.names) for b in p.blocks],[64,1])
        self.assertEqual(p.payload()['readout'],32768)
        self.assertIsNone(p.blocks[0].matrix)
        p.wake('5')
        self.assertEqual((p.wakes,p.sleeps),(1,2))
        first = p.blocks[0].matrix.copy()
        p.update(3,np.arange(8)==3)
        self.assertEqual(np.linalg.matrix_rank(first-p.blocks[0].matrix),1)
        for w in p.locations:
            p.wake(w)
            np.testing.assert_allclose(p.read(),posterior(p.stats[w].wins),atol=1.e-13,rtol=0.)
            if w!='5':
                np.testing.assert_array_equal(p.stats[w].wins,evidence(int(w)).wins)
        self.assertEqual(p.updates,1)

    def test_collinear_and_partial_blocks(self):
        b = Blocks()
        b.accept('a',UNIT[0],evidence(0))
        b.accept('b',UNIT[0]+1.e-12*UNIT[1],evidence(2))
        b.accept('c',UNIT[1],evidence(3))
        self.assertEqual([s.names for s in b.blocks],[['a','c'],['b']])
        self.assertEqual(b.wakes,1)
        for name in ('a','b','c','b','a'):
            b.wake(name)
            np.testing.assert_allclose(b.read(),posterior(b.stats[name].wins),atol=1.e-13,rtol=0.)

    def test_drift_aborts_update(self):
        bank = Blocks()
        bank.accept('first',UNIT[0],evidence(0))
        bank.accept('second',UNIT[1],evidence(1))
        w = bank.blocks[0].matrix.copy()
        bank.dual = UNIT[0]+UNIT[1]
        with self.assertRaises(ArithmeticError):
            bank.update(2,np.arange(8)==0)
        np.testing.assert_array_equal(bank.blocks[0].matrix,w)
        np.testing.assert_array_equal(bank.stats['second'].wins,evidence(1).wins)
        self.assertEqual(bank.updates,0)

    def test_invalid_or_unknown(self):
        b = Blocks()
        for x in (np.zeros(64),np.full(64,np.inf),np.zeros(6)):
            with self.assertRaises(ValueError):
                key_vector(x)
        with self.assertRaises(ValueError):
            b.wake('unknown')
        with self.assertRaises(ValueError):
            b.read()
        self.assertEqual(b.payload()['readout'],0)


if __name__=='__main__':
    unittest.main()
