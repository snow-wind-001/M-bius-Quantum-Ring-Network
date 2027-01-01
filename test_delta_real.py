"""Offline deterministic controls for the E20 chronological rating experiment."""
import unittest

import numpy as np

from experiments.delta_real import (BUDGETS, FULL, Cohort, Learner, course, design, era4, era5,
                                    evaluate, readout, slots)
from mqr.studies.delta_real import CODES, rotate


def synthetic(n=32):
    history = []
    for i in range(n):
        j = np.arange(90)
        history.append(np.stack((j*0+i,j,(i+j)%5+1,4*j+i),1))
    c = Cohort.make(history,42)
    x = np.random.default_rng(101).normal(size=(90,35))
    x[:,0] = 1.
    rates = np.broadcast_to(np.array([.85,.60,.28]),(90,3))
    return c,x,rates


class TestDeltaReal(unittest.TestCase):
    def test_prior_masks(self):
        self.assertEqual(len(BUDGETS),15)
        self.assertEqual(BUDGETS,sorted(BUDGETS,key=lambda a:(sum(a),a[1])))
        for a,b,c in BUDGETS:
            self.assertTrue(a==6 and a>b>c>=0)
        for n in range(7):
            self.assertEqual(len(slots(n)),n)
            self.assertTrue(all(0<=i<6 for i in slots(n)))
        with self.assertRaises((ValueError,AssertionError)):
            slots(7)

    def test_rotation_inversion(self):
        x = np.arange(91.).reshape(7,13)
        for t in (-53,-13,-7,-2,0,1,6,13,26,75):
            for axis in (0,1):
                y = rotate(x,t,axis)
                np.testing.assert_array_equal(rotate(y,-t,axis),x)
                self.assertEqual(np.linalg.norm(y),np.linalg.norm(x))
        np.testing.assert_array_equal(CODES@CODES.T,np.eye(3))

    def test_response_projection_and_eligibility(self):
        old = np.array([0,1,2])
        p = Learner(3,2,.12,.04)
        p.begin(old,1.)
        p.pay(np.ones((3,2)),np.full(3,.4),np.array([0,1,1]))
        ref = p.read(old)
        p.begin((old+1)%3,.8)
        p.pay(np.full((3,2),.7),np.full(3,.5),np.array([1,0,0]))
        np.testing.assert_allclose(p.read(old),ref,atol=1.e-14,rtol=0)
        self.assertGreater(np.linalg.norm(p.export()-ref),.01)
        with self.assertRaises((ValueError,AssertionError)):
            p.begin(old,.8)

    def test_exact_standardized_regression(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(7,4))
        bit = (rng.uniform(size=7)>.5).astype(int)
        base = rng.uniform(.1,.9,7)
        p = Learner(1,4,.12,.04)
        p.begin(np.zeros(1,dtype=int),0.)
        for j in range(len(bit)):
            p.pay(x[j:j+1],base[j:j+1],bit[j:j+1])
        y = (bit-base)/np.sqrt(base*(1-base))
        exact = np.linalg.solve(np.linalg.inv(p.prior)+x.T@x,x.T@y)
        np.testing.assert_allclose(exact,p.export()[0],atol=1.e-13,rtol=0)
        self.assertEqual(p.paid,7)

    def test_strict_tie_removal(self):
        i = np.arange(200)
        groups = course(np.stack((0*i,i,1+i%5,i//5),1))
        self.assertEqual(len(groups),9)
        for u,v in zip(groups,groups[1:]):
            self.assertLess(u[-1,3],v[0,3])

    def test_abstain_without_revealed_labels(self):
        c,x,rates = synthetic()
        b = (6,4,1)
        base = evaluate(c,x,rates,(.12,.12,.8),b,measure=True)
        for j,k in enumerate(b):
            support = c.blocks[2*j]
            hidden = [i for i in range(6) if i not in slots(k)]
            support[:,hidden,2] = 6-support[:,hidden,2]
            c.blocks[2*j+1][:,:,2] = 6-c.blocks[2*j+1][:,:,2]
        replay = evaluate(c,x,rates,(.12,.12,.8),b,measure=True)
        np.testing.assert_array_equal(base['keys'],replay['keys'])
        self.assertFalse(np.array_equal(base['error'],replay['error']))
        self.assertEqual(replay['stats']['paid'],32*11)
        self.assertLess(replay['stats']['held_shift'],1.e-13)

    def test_monotone_calendar_fences(self):
        i = np.arange(500)
        u = np.stack((i*0,i,i%5+1,i),1)
        self.assertEqual(era4(u)[0,3],232)
        self.assertEqual(len(era5(u,np.zeros(500,dtype=int))),0)
        self.assertEqual(era5(u[:130],np.zeros(500,dtype=int))[0,3],72)

    def test_control_coordinate_invariance(self):
        c,x,rates = synthetic()
        cases = [evaluate(c,x,rates,(.2,.12,.7),FULL,variant,m)
                 for variant,m in [('carry',True),('array',True),('carry',False)]]
        for case in cases[1:]:
            for key in ('keys','error','entry'):
                np.testing.assert_allclose(case[key],cases[0][key],atol=1.e-13,rtol=0)

    def test_shared_readout_identity(self):
        c,x,rates = synthetic()
        states = evaluate(c,x,rates,(.12,.12,.8),FULL,measure=True)
        for recall in (True,False):
            model = np.r_[np.zeros(10),np.ones(4)]
            y = readout(c,x,rates,states['keys'],states['keys'],model,recall)
            focus = 'recall' if recall else 'error'
            np.testing.assert_allclose(y['error'],states[focus],atol=1.e-13,rtol=0)
        d,p,y = design(c,x,rates,states['keys'],None)
        self.assertEqual(d.shape,(32,3,4,10))
        self.assertEqual(p.shape,y.shape)


    def test_discard_first_preserves_second_only(self):
        c,x,rates = synthetic()
        all_three = evaluate(c,x,rates,(.12,.12,.8),(6,5,3),'recent',True)
        c.blocks[0][:,:,2] = 6-c.blocks[0][:,:,2]
        other = evaluate(c,x,rates,(.12,.12,.8),(6,5,3),'recent',True)
        self.assertFalse(np.allclose(all_three['keys'][:,0],other['keys'][:,0]))
        np.testing.assert_allclose(all_three['keys'][:,1:],other['keys'][:,1:],atol=1.e-13,rtol=0.)

    def test_role_recall_has_no_access_to_label(self):
        c,x,rates = synthetic()
        args = (c,x,rates,(.12,.12,.8),(6,5,3),'carry',True)
        first = evaluate(*args)
        for part in c.blocks[6:]:
            part[:,:,2] = 6-part[:,:,2]
        rerun = evaluate(*args)
        np.testing.assert_array_equal(first['keys'],rerun['keys'])
        np.testing.assert_array_equal(first['error'],rerun['error'])
        self.assertFalse(np.array_equal(first['recall'],rerun['recall']))


if __name__=='__main__':
    unittest.main()
