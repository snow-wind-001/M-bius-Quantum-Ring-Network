"""Deterministic checks for paid acquisition, symmetry, memory and retention."""
import unittest

import numpy as np
import torch

from experiments.crossing42_predict import Predictor, candidates, fit
from experiments.crossing42_run import SEEDS, tasks
from mqr.studies.crossing42_student import Student, gain, probability, readout
from mqr.studies.strait41_space import infer


class ConditionalStudentTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.x = self.rng.normal(size=(16,3))
        self.points = list(range(16))

    def test_reset_sign_and_first_update(self):
        for bit in (0,1):
            s = Student()
            s.begin('青')
            s.update(np.array([1.,-1.,-.4]),1)
            s.update(np.array([1.,1.,.05]),1)
            s.seal()
            prior = s.shared['青'].copy()
            self.assertGreater(np.linalg.norm(prior-1/3),.15)
            s.begin('青')
            np.testing.assert_array_equal(s.p,np.zeros(3))
            self.assertEqual(s.choose(self.x,self.points)[1],0)
            gap = np.array([.12,-.1,.3])
            s.update(gap,bit)
            np.testing.assert_allclose(s.shared['青'],.997*prior+.001,atol=1e-14)
            np.testing.assert_allclose(s.p,(2*bit-1)*.997*prior*.94*np.tanh(6*gap),atol=1e-14)

    def test_reflected_evidence_preserves_rule(self):
        a,b = Student(),Student()
        for _ in range(8):
            for s in (a,b):
                s.begin('名')
            for j in range(6):
                gap = self.rng.normal(size=3)
                a.update(gap,j%2)
                b.update(gap,1-j%2)
                np.testing.assert_allclose(a.p,-b.p,atol=1.e-13)
                np.testing.assert_allclose(a.shared['名'],b.shared['名'],atol=1.e-13)
            for s in (a,b):
                s.seal()
        np.testing.assert_allclose(a.recall(0),-b.recall(0),atol=1.e-13)

    def test_behavioral_collision_and_limit(self):
        # Sealed signs disagree by meaning. Old margin .8, shared margin -.8.
        packet = np.array([.9,0.,0.,0.,.1,0.,1.,1.,0.,.8])
        current = np.array([.1,.9,0.])
        w,share = readout(packet,current)
        self.assertAlmostEqual(share,.125)
        self.assertAlmostEqual(w@packet[6:9],.6)
        self.assertAlmostEqual(readout(packet,current,'half')[0].sum(),0.)
        np.testing.assert_allclose(readout(packet,current,'fixed')[0],[.9,-.1,0.])

    def test_finite_guarantee_on_random_inputs(self):
        for _ in range(300):
            p = self.rng.dirichlet(np.ones(6))
            a = self.rng.normal(size=3)
            a *= np.sign(a@(p[:3]-p[3:]))
            m = a@(p[:3]-p[3:])
            row = np.r_[p,a,m]
            q = self.rng.dirichlet(np.ones(3))
            w,fraction = readout(row,q)
            self.assertGreaterEqual(a@w,.75*m-1.e-12)
            self.assertLessEqual(np.abs(w).sum(),1.+1.e-12)
            if fraction<.5:
                self.assertAlmostEqual(a@w,.75*m,places=11)

    def test_no_feedback_and_read_only_revisit(self):
        s = Student()
        s.begin('a')
        with self.assertRaises(ValueError):
            s.seal()
        s.update(np.ones(3),1)
        s.seal()
        copy = s.blocks[0].copy()
        old = s.shared['a'].copy()
        for _ in range(8):
            self.assertFalse(s.choose(self.x,self.points,0)[2])
        np.testing.assert_array_equal(copy,s.blocks[0])
        np.testing.assert_array_equal(old,s.shared['a'])

    def test_orthogonal_blocks_and_direct_table(self):
        actors = Student(),Student(direct=True)
        for lesson in range(19):
            for s in actors:
                s.begin(str(lesson%3))
            for j in range(16):
                x = self.rng.normal(size=(16,3))
                a,b = [s.choose(x,self.points) for s in actors]
                self.assertEqual(a[:3],b[:3])
                if a[2]:
                    i,k = a[0]
                    for s in actors:
                        s.update(x[k]-x[i],j%2)
            for s in actors:
                self.assertLessEqual(len(s.cards),8)
                s.seal()
            for j in range(lesson+1):
                np.testing.assert_allclose(actors[0].read(j),actors[1].read(j),atol=1.e-10)
                np.testing.assert_allclose(actors[0].recall(j),actors[1].recall(j),atol=1.e-10)
        self.assertEqual(len(actors[0].blocks),4)
        self.assertEqual(actors[0].memory(),actors[1].memory())

    def test_mutual_information_and_payment(self):
        s = Student()
        s.begin('x')
        gap = self.x[1:]-self.x[0]
        q = probability(gap)
        r = q@s.post
        kl = (q*np.log(q/r[:,None])+(1-q)*np.log((1-q)/(1-r[:,None])))@s.post
        np.testing.assert_allclose(gain(gap,s.post),kl,atol=1.e-14)
        for i in range(16):
            action = s.choose(np.zeros_like(self.x),self.points)
            self.assertEqual(action[2],i==0)
            if action[2]:
                s.update(np.zeros(3),0)
        self.assertEqual(len(s.cards),1)

    def test_all_nine_actual_targets(self):
        for seed in SEEDS:
            curriculum = tasks(seed)
            self.assertEqual(len({q[:2] for q,_ in curriculum}),9)
            for j in range(0,9,3):
                self.assertEqual(len({x[1] for _,x in curriculum[j:j+3]}),3)
            self.assertTrue(all(q[2] in (-1,1) for q,_ in curriculum))

    def test_batched_orbit_is_aligned(self):
        torch.manual_seed(4222)
        model = Predictor.__new__(Predictor)
        model.ids = torch.tensor(fit.SYMMETRY.reshape(-1))
        model.inv = torch.tensor(fit.INVERSE)
        model.networks = [fit.Comparison(joint=True).eval()]
        model.mode = 'joint'
        x = torch.randn(3,3,32,10,10)
        single,orbit = model.forecast(x)
        for value,flag in [(single,False),(orbit,True)]:
            np.testing.assert_allclose(value[0],infer(model.networks[0],x,flag).numpy(),atol=1.e-5)
        values = orbit[0,0]
        v = candidates(values,0,0,self.points)
        np.testing.assert_allclose(v[:,1],values[0,:16]-values[1,:16])


if __name__=='__main__':
    unittest.main()
