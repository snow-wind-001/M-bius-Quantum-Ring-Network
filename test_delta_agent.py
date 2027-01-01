"""Independent checks of novelty, risk-controlled reuse, active questions and knowledge routing."""
from copy import deepcopy
import unittest

import numpy as np

from analysis.delta_verify import brute, tree, search_check
from mqr.studies.delta_agent import THRESHOLD, Learner, permutation, new_task
from mqr.studies.delta_focus import Focus, finished
from mqr.studies.delta_teach import Curious, entropy
from mqr.studies.delta_trust import Adaptive

KEYS = np.eye(64)


def ready(student):
    for x in (10,12,34,79,14,6,88,27):
        student.observe(x)
    return student


class TestEvidence(unittest.TestCase):
    def test_permanent(self):
        self.assertLess(brute()['marginal_absolute'],1.e-12)

    def test_extreme_evidence(self):
        a = np.eye(8)
        mass,m = permutation(a)
        self.assertEqual(mass,1.)
        np.testing.assert_array_equal(m,a)
        a[0] = a[1]
        self.assertEqual(permutation(a)[0],0.)
        with self.assertRaises(ValueError):
            permutation(-a)

    def test_optional_stopping(self):
        z = tree(9)
        self.assertLess(z['residual'],1.e-11)
        self.assertTrue(all(0<p<1./THRESHOLD for p in z['ever']))

    def test_admit_and_revoke(self):
        g = new_task([('a',np.arange(8))],2,'guard')
        self.assertEqual(g.estimate()[1][-1],1.)
        g.wins[np.arange(8),np.arange(8)] += 7
        m,w,r,_ = g.estimate()
        self.assertGreater(r,THRESHOLD)
        self.assertGreater(w[0],.99)
        np.testing.assert_allclose(m.sum(1),1.,rtol=1.e-13)
        g.wins[np.arange(8),np.arange(7,-1,-1)] += 14
        z,w,r,_ = g.estimate()
        self.assertLess(r,1.)
        self.assertEqual(w[-1],1.)
        np.testing.assert_array_equal(z.argmax(1),np.arange(7,-1,-1))

    def test_unchanged_risk_never_buys(self):
        self.assertTrue(finished(np.eye(8)))
        self.assertFalse(finished(np.full((8,8),1./8)))
        p = ready(Curious())
        o = p.ask('a',KEYS[0],3,True,[2,35],'random',feedback=False)
        self.assertFalse(o.offer.buy)
        m = p.weights.copy()
        with self.assertRaises(ValueError):
            p.settle(True)
        p.settle(None)
        np.testing.assert_array_equal(p.weights,m)
        self.assertEqual(p.paid,0)
        with self.assertRaises(ValueError):
            p.ask('b',KEYS[1],3,True,[2,35],'active',feedback=False)
        self.assertNotIn('b',p.names)

    def test_all_masks(self):
        self.assertEqual(search_check()['pairs'],8448)

    def test_choice_before_receipt(self):
        a,b = ready(Curious()),ready(Curious(fifo=True))
        for t in range(12):
            left = a.ask('a',KEYS[0],0,False,list(range(12)),'active')
            right = b.ask('a',KEYS[0],0,False,list(range(12)),'active')
            self.assertEqual(left,right)
            self.assertEqual(a.paid,t)
            self.assertEqual(left.hypotheses,528)
            a.settle(t%3==1)
            b.settle(t%3==1)
        np.testing.assert_array_equal(a.weights,b.weights)
        np.testing.assert_allclose(entropy(np.array([.25])),entropy(np.array([.75])))

    def test_reuse_estimator_is_causal(self):
        p = ready(Adaptive())
        for i in range(2):
            p.activate(str(i),KEYS[i])
            skill = p.book[str(i)]
            skill.wins[np.arange(8),np.arange(8)] += 5
            p._write(str(i),skill.posterior()[0],0)
            self.assertAlmostEqual(skill.share,.5)
        p.activate('2',KEYS[2])
        self.assertGreater(p.book['2'].share,.5)
        prior = deepcopy(p.trust)
        p.activate('0',KEYS[0])
        p.activate('1',KEYS[1])
        np.testing.assert_array_equal(p.trust,prior)
        self.assertNotIn('2',p.promoted)

    def test_failed_activation_keeps_history(self):
        for p in (Learner(),Focus(),Adaptive()):
            p.activate('a',KEYS[0])
            with self.assertRaises(ValueError):
                p.activate('b',KEYS[0])
            self.assertEqual(p.active,'a')
            self.assertEqual(list(p.names),['a'])
            self.assertEqual(set(),getattr(p,'promoted',set()))


if __name__=='__main__':
    unittest.main()
