"""Exhaustive checks of the one-reply decision rule and signed teaching."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis.crossing42_stream import condition, vote
from experiments import crossing42_run as run
from mqr.studies.crossing42_select import accuracy_gain, choose
from mqr.studies.crossing42_student import probability


class SelectionTest(unittest.TestCase):
    def test_integrated_risk_by_enumeration(self):
        rng = np.random.default_rng(420009)
        for n in (1,9,120):
            p = rng.dirichlet(np.ones(6))
            x = rng.normal(size=(n,3))
            q = probability(x)
            def accuracy(w):
                win = q@w
                return np.maximum(win,1.-win).mean()
            result = []
            for r in q:
                value = -accuracy(p)
                for likelihood in (r,1-r):
                    w = p*likelihood
                    value += w.sum()*accuracy(w/w.sum())
                result.append(value)
            score = accuracy_gain(x,p)
            np.testing.assert_allclose(score,result,rtol=0.,atol=1.e-13)
            self.assertGreaterEqual(score.min(),-1.e-13)
            self.assertLessEqual(score.max(),.5+1.e-13)

    def test_ambiguous_and_known_answers(self):
        x = np.zeros((16,3))
        for mode in ('info','risk','first'):
            self.assertEqual(choose(x,np.ones(6)/6,mode),0)
        gaps = np.random.default_rng(1).normal(size=(70,3))
        np.testing.assert_allclose(accuracy_gain(gaps,np.eye(6)[0]),0.,atol=1.e-13)
        with self.assertRaises(ValueError):
            accuracy_gain(gaps,np.ones(6))

    def test_hidden_side_only_reverses_strict_gaps(self):
        def read(engine, history, lag):
            return np.arange(100,dtype=np.int64)*(lag+1)
        with patch.object(run.base.judge,'read',read):
            for t in range(3):
                a = run.judge(None,[],(t,0,1),[3,6])
                b = run.judge(None,[],(t,0,-1),[3,6])
                self.assertEqual((a,b),(1,0) if t==0 else (0,1))
        with patch.object(run.base.judge,'read',return_value=np.zeros(100,dtype=np.int64)):
            for side in (-1,1):
                self.assertEqual(run.judge(None,[],(0,0,side),[6,1]),1)

    def test_counterfactuals_do_not_mix_sides(self):
        post = np.array([[1,2,3,4,5,6]],float)/21
        np.testing.assert_allclose(condition(post,'known_side',1,-1),-np.array([[4.,5.,6.]])/15)
        np.testing.assert_allclose(condition(post,'known_name',1,1),[[0,-3/7,0]])
        np.testing.assert_allclose(condition(post,'bank',1,-1),-np.ones((1,3))/7)

    def test_first_vote_cannot_select_a_meaning(self):
        cards = [[(np.array([1.,-.2,.3]),1,0)],[(np.array([-1.,1.,1.]),1,0)]]
        result = vote(cards,['same','same'])
        for t in result.tracks:
            np.testing.assert_array_equal(t[0],np.ones(6)/6)
            np.testing.assert_array_equal(t[1][:3]+t[1][3:],np.ones(3)/3)


if __name__=='__main__':
    unittest.main()
