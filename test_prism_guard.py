"""Deterministic E33 tests without inference, a checkpoint or network access."""

import unittest

import numpy as np

from experiments.prism_guard import environment
from mqr.studies.prism_guard import ARMS, Codes, Guarded, Readout, install, projection


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(331)
        self.keys = self.g.normal(size=(12,9))
        self.keys /= np.linalg.norm(self.keys,axis=1,keepdims=True)
        self.z = self.keys[-1]

    def test_hard_minimum_norm(self):
        old = self.keys[:6]
        p = projection(self.z,old,'hard',cap=1.e6)
        self.assertEqual(p.rank,6)
        np.testing.assert_allclose(old@p.u,0.,atol=1.e-13)
        minimum = np.linalg.lstsq(np.vstack([old,self.z]),np.r_[np.zeros(6),1.],rcond=None)[0]
        np.testing.assert_allclose(minimum,p.u,atol=1.e-12)
        state = self.g.normal(size=(9,12))
        initial = old@state
        target = self.g.normal(size=12)
        install(state,self.z,target,p)
        np.testing.assert_allclose(old@state,initial,atol=1.e-12)
        np.testing.assert_allclose(self.z@state,target,atol=1.e-12)

    def test_hard_infeasible_full_and_alias(self):
        matrix = self.g.normal(size=(9,12))
        before = matrix.copy()
        for old,reason in ((np.eye(9),'rank'),(self.z[None],'span')):
            p = projection(self.z,old,'hard')
            self.assertEqual(p.status,reason)
            self.assertEqual(install(matrix,self.z,np.ones(12),p),0.)
            np.testing.assert_array_equal(matrix,before)

    def test_near_collinear_upper_limit(self):
        old = np.array([[1.,0.]])
        k = np.array([np.sqrt(1-.01**2),.01])
        self.assertEqual(projection(k,old,'hard').status,'gain')
        self.assertAlmostEqual(projection(k,old,'hard',cap=110.).gain,100.)
        soft = projection(k,old)
        self.assertLess(soft.gain,2.)
        self.assertAlmostEqual(float(soft.u@k),1.)

    def test_soft_kkt_and_drift(self):
        k = self.keys[:-1]
        plan = projection(self.z,k)
        gram = np.eye(9)+12*k.T@k
        lhs = gram @ plan.u
        np.testing.assert_allclose(lhs,(lhs@self.z)*self.z,atol=2e-13)
        self.assertLess(plan.old_energy,plan.plain_energy)
        alternative = self.g.normal(size=9)
        alternative -= (alternative@self.z)*self.z
        candidate = alternative+plan.u
        self.assertAlmostEqual(float(candidate@gram@candidate-plan.u@gram@plan.u),
                               float(alternative@gram@alternative),places=11)

    def test_alias_cannot_escape_soft_penalty(self):
        plan = projection(self.z,self.z[None,:],'soft')
        self.assertAlmostEqual(plan.old_energy,1.)
        np.testing.assert_allclose(plan.u,self.z,atol=1.e-13)

    def test_updates_telescope_for_fixed_key(self):
        p = projection(self.z,self.keys[:5])
        state = self.g.normal(size=(9,12))
        one = state.copy()
        for t in self.g.normal(size=(32,12)):
            install(state,self.z,t,p)
        install(one,self.z,t,p)
        np.testing.assert_allclose(one,state,atol=1.e-13)

    def test_bad_key_or_budget(self):
        with self.assertRaises(ValueError):
            projection(self.z*2,self.keys)
        with self.assertRaises(ValueError):
            projection(self.z,self.keys,penalty=-1.)


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(33108)
        logits = np.tile(np.eye(6)*3.,(12,1))
        self.codes = Codes(logits)

    def teach(self, s, key=(0,1)):
        self.assertTrue(s.listen(key))
        for i in range(4):
            x = self.rng.normal(size=12)
            prediction = int(s.w @ x > 0)
            a,buy,_ = s.propose(key,x)
            self.assertEqual(a,prediction)
            self.assertTrue(buy)
            s.settle(i%2==0)

    def test_fixed_budget_and_no_private_snapshot(self):
        s = Guarded(ARMS['soft24'],self.codes)
        self.teach(s)
        self.teach(s,(2,3))
        s.seal()
        self.assertEqual(len(s.axes),4)
        self.assertFalse(s.saved)
        self.assertEqual(s.memory.W.shape,(24,12))
        self.assertFalse(s.listen((0,1)))
        self.assertFalse(s.propose((0,1),np.ones(12))[1])
        s.settle(None)
        self.assertEqual(s.paid,8)

    def test_unpaid_refusal_does_not_learn(self):
        s = Guarded(ARMS['hard24'],self.codes)
        self.teach(s)
        initial = s.memory.W.copy()
        self.assertFalse(s.listen((6,7)))
        self.assertEqual(s.memory.plan.status,'span')
        self.assertFalse(s.propose((6,7),np.ones(12))[1])
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(None)
        s.seal()
        np.testing.assert_array_equal(s.memory.W,initial)
        self.assertEqual(s.memory.keys,[(0,1)])
        self.assertEqual(s.paid,4)

    def test_active_drift_and_restore(self):
        s = Guarded(ARMS['hard36'],self.codes)
        self.teach(s)
        expected = s.w.copy()
        self.teach(s,(2,3))
        self.assertFalse(s.listen((0,1)))
        np.testing.assert_allclose(s.w,expected,atol=1.e-11)

    def test_receipt_order_and_w_no_leak(self):
        s = Guarded(ARMS['free24'],self.codes)
        key = (0,1)
        self.assertTrue(s.listen(key))
        initial = s.w.copy()
        s.propose(key,np.ones(12))
        np.testing.assert_array_equal(initial,s.w)
        with self.assertRaises(ValueError):
            s.listen((2,3))
        s.settle(True)
        with self.assertRaises(ValueError):
            s.settle(False)
        self.assertGreater(np.linalg.norm(s.w),0.)

    def test_prior_off(self):
        student = Guarded(ARMS['cold_soft24'],self.codes)
        self.teach(student)
        student.seal()
        self.assertFalse(student.axes)
        np.testing.assert_array_equal(student.prior((2,3))[0],np.eye(12))

    def test_direct_table_eviction(self):
        store = Readout(ARMS['nearest24'],self.codes)
        for i in range(25):
            store.prepare((i,71))
            store.publish(np.full(12,i))
            store.close()
        self.assertNotIn((0,71),store.keys)
        self.assertEqual(len(store.keys),24)
        np.testing.assert_array_equal(store.read([(24,71)]),np.full((1,12),24))

    def test_all_held_utterances_are_unseen(self):
        stream = environment(33101,'interrupted')
        training = {w for k,_,_,_ in stream for w in k}
        held = {w for *_,variants in stream for pair in variants for w in pair}
        self.assertFalse(training & held)
        self.assertEqual((len(training),len(held)),(48,24))
        self.assertEqual(sum(not row[2] for row in stream),36)


if __name__=='__main__':
    unittest.main()
