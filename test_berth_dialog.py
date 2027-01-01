"""Offline causal and mathematical checks for E37 Taskmaster field transfer."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

from analysis.berth_dialog_score import assess, n80, study
from experiments.berth_dialog import TASKS, match_new, questions
from mqr.studies.berth_dialog import Student, design, project, words


class FieldTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3720)
        self.scores = self.rng.uniform(-1.,1.,(100,4))
        self.cues = self.rng.choice([-1.,1.],(100,2))
        self.x = design(self.scores[:,:3],self.cues,'main')
        self.y = np.tile([1,-1],50)
        self.courses = [(np.arange(i,i+4),np.arange(i+4,i+10)) for i in range(0,50,10)]
        self.streams = [self.courses,[(a+50,b+50) for a,b in self.courses]]

    def test_time_order_and_no_agent(self):
        np.testing.assert_array_equal(self.x[:,1:4],self.scores[:,:3])
        cut = design(self.scores[:,:3],self.cues,'noagent')
        np.testing.assert_array_equal(cut[:,[1,3,4]],np.zeros((100,3)))
        np.testing.assert_array_equal(cut[:,[2,5]], self.x[:,[2,5]])
        x = self.scores.copy()
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            design(x[:,:3],self.cues,'main')

    def test_cues_and_prompt_isolation(self):
        a,b = [(f'How many people?',f'A group of <n>.',d) for d in
               ('restaurant_reservation','auto_repair')]
        np.testing.assert_array_equal(words([a,b]),np.ones((2,2)))
        self.assertEqual(questions(a)[:6],questions(b)[:6])
        self.assertNotEqual(questions(a)[6:],questions(b)[6:])
        self.assertNotIn('Agent:',questions(a)[2])
        self.assertNotIn('Customer:',questions(a)[0])
        self.assertIn('A. a date',questions(a)[4])
        self.assertIn('B. a date',questions(a)[5])

    def test_global_exclusion_and_turn_match(self):
        d,pos,neg = TASKS[0]
        labels = [d+'.'+side[0] for side in (pos,neg)]
        def row(i,seq,label,a,b):
            return labels[label],str(i),(a,b),tuple('u'*seq)
        rows = [row(1,4,0,'a','b'),row(2,4,1,'c','d'),row(3,4,0,'e','f'),
                row(4,4,1,'g','h'),row(5,6,0,'i','j'),row(6,7,1,'k','l')]
        pairs = match_new(rows,{('f','x')})[d]
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0][0][1],'1')
        self.assertEqual(len(pairs[0][1][3]),4)

    def test_projection(self):
        h = np.array([[2.,1.],[1.,2.]])
        x = np.array([-2.,0.])
        w,n,slack = project(x,lambda a:np.linalg.solve(h,a),[(np.array([1.,0.]),2.)])
        self.assertEqual(n,1)
        self.assertGreaterEqual(slack,-1.e-12)
        np.testing.assert_allclose(w,[2.,-2.],atol=1.e-12)
        constraints = [(np.eye(2)[0],1.),(np.eye(2)[1],2.),(np.eye(2)[0]*2.,2.)]
        w,n,_ = project(-np.ones(2),lambda a:a,constraints)
        self.assertEqual(n,2)
        np.testing.assert_allclose(w,[1.,2.],atol=1.e-12)
        with self.assertRaises(ArithmeticError):
            project(np.zeros(2),lambda a:a,[(np.zeros(2),1.)])

    def test_predecision_and_zero_cost(self):
        p = Student()
        initial = deepcopy(p)
        pred,buy = p.decide(self.x[0],False)
        self.assertEqual(pred,int(initial.predict(self.x[0])))
        self.assertFalse(buy)
        np.testing.assert_array_equal(p.r,initial.r)
        with self.assertRaises(RuntimeError):
            p.pay(1)
        p.decide(self.x[1],True)
        with self.assertRaises(RuntimeError):
            p.decide(self.x[2])
        with self.assertRaises(RuntimeError):
            p.seal()
        p.pay(int(self.y[1]))
        self.assertEqual(p.n,1)

    def test_exact_metric_and_constraints(self):
        a,b = Student(),Student('direct')
        h = 2*np.eye(6)
        for support,_ in self.courses:
            for i in support:
                h += np.outer(self.x[i],self.x[i])
                for s in (a,b):
                    s.decide(self.x[i],True)
                    s.pay(int(self.y[i]))
                    for z,m in s.constraints:
                        self.assertGreaterEqual(z@s.w,m-1.e-10)
                np.testing.assert_allclose(a.r.T@a.r,h,atol=1.e-12)
                np.testing.assert_allclose(b.r,h,atol=1.e-12)
                np.testing.assert_allclose(a.w,b.w,atol=1.e-11)
            a.seal()
            b.seal()
        limits = len(a.constraints)
        a.reset_metric()
        self.assertEqual(len(a.constraints),limits)
        np.testing.assert_allclose(a.solve(a.b),a.w,atol=1.e-12)

    def test_labels_outside_training_never_change_learning(self):
        one = study(self.x,self.y,self.courses,'main')
        altered = self.y.copy()
        for _,q in self.courses:
            altered[q] *= -1
        for (t,_),buys in zip(self.courses,one['purchases']):
            altered[t[~np.array(buys)]] *= -1
        other = study(self.x,altered,self.courses,'main')
        np.testing.assert_array_equal(one['weights'],other['weights'])
        self.assertEqual(one['purchases'],other['purchases'])

    def test_threshold_and_mirrored_costs(self):
        self.assertEqual(n80([1.,.6,.81,.9]),(0,2))
        self.assertEqual(n80([.81,.7]),(0,5))
        self.assertEqual(n80([.2,.4,.6]),(5,5))
        r = assess(self.scores,self.cues,self.cues[:,0],self.y,self.streams)
        self.assertTrue(r['direct_match'])
        for k in ('same','weights_same'):
            self.assertEqual(r['metrics'][k]['paid'],r['metrics']['main']['paid'])
        with self.assertRaises(ValueError):
            assess(self.scores,self.cues,self.cues[:,0],self.y,self.streams[:1])


if __name__ == '__main__':
    unittest.main()
