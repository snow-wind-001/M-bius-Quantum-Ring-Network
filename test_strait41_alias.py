"""E41B constructed comparisons, isolated aliases, and known conflicting lessons."""
import unittest

import numpy as np

from mqr.studies.strait41_alias import Lexicon, information, likelihood, UNIFORM


class ShorthandTests(unittest.TestCase):
    def test_information_and_confidence(self) -> None:
        rows = np.array([[1.,1.,1.],[1.,0.,-1.],[0.,0.,0.]])
        q = likelihood(rows)
        np.testing.assert_allclose(likelihood(-rows),1.-q,atol=1.e-15)
        expect = (UNIFORM * (q*np.log(q/(q@UNIFORM)[:,None])+
                    (1-q)*np.log((1-q)/(1-q@UNIFORM)[:,None]))).sum(1)
        np.testing.assert_allclose(information(rows,UNIFORM),expect,atol=1.e-15,rtol=0.)
        self.assertEqual(int(expect.argmax()),1)
        np.testing.assert_allclose(information(rows,np.eye(3)[0]),0.,atol=1.e-15,rtol=0.)

    def test_answer_only_after_commitment(self) -> None:
        x = np.random.default_rng(4101).normal(size=(16,3))
        arms = [Lexicon(),Lexicon()]
        decisions = []
        for bit,s in enumerate(arms):
            s.begin('名字')
            decisions.append(s.choose(x,list(range(16))))
            ab = decisions[-1][0]
            np.testing.assert_array_equal(s.p,UNIFORM)
            s.update(x[ab[1]]-x[ab[0]],bit)
        self.assertEqual(decisions[0],decisions[1])
        self.assertGreater(np.max(abs(arms[0].p-arms[1].p)),.1)

    def test_conflict(self) -> None:
        a = np.array([1.,-1.,0.])
        for policy in ('bank','free','solo'):
            s = Lexicon(policy)
            s.begin('同一个')
            s.update(a,1)
            before = s.p@a
            s.seal()
            s.begin('同一个')
            steps = [s.update(a,0)[1] for _ in range(6)]
            if policy=='bank':
                self.assertLess(min(steps),1.)
                self.assertAlmostEqual(s.p@a,.5*before,places=11)
                self.assertAlmostEqual(s.recall(0)@a,.75*before,places=11)
            elif policy=='free':
                self.assertLess(s.recall(0)@a,0.)
            else:
                self.assertAlmostEqual(s.recall(0)@a,before,places=11)

    def test_separate_keys_and_growth(self) -> None:
        a,b = Lexicon(),Lexicon(direct=True)
        rng = np.random.default_rng(4189)
        for i in range(19):
            d = rng.normal(size=3)
            for s in (a,b):
                s.begin(str(i))
                np.testing.assert_array_equal(s.p,UNIFORM)
                s.update(d,i%2)
                s.seal()
                self.assertEqual(len(s.blocks),i//6+1)
            for j in range(i+1):
                np.testing.assert_allclose(a.read(j),b.read(j),rtol=0.,atol=2.e-14)
                np.testing.assert_allclose(a.recall(j),b.recall(j),rtol=0.,atol=2.e-14)
        self.assertEqual(a.memory(),b.memory())

    def test_no_new_evidence_no_change(self) -> None:
        for policy,expected in [('bank',1),('solo',1),('five',5)]:
            s = Lexicon(policy)
            s.begin('窗口')
            for _ in range(16):
                ij,act,ask,_ = s.choose(np.zeros((16,3)),list(reversed(range(16))))
                self.assertEqual((ij,act),([0,1],1))
                if ask:
                    s.update(np.zeros(3),0)
            self.assertEqual(len(s.cards),expected)
            s.seal()
            v = s.recall(0)
            decision = s.choose(np.zeros((16,3)),list(range(16)),0)
            self.assertFalse(decision[2])
            np.testing.assert_array_equal(v,s.recall(0))
            with self.assertRaises(IndexError):
                s.recall(-1)


if __name__=='__main__':
    unittest.main()
