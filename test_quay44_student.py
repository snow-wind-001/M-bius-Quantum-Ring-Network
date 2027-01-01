"""Small deterministic checks of expected classification gain and causal transfer."""
import unittest

import numpy as np

from mqr.studies.crossing42_student import gain, probability
from mqr.studies.quay44_memory import learner
from mqr.studies.quay44_student import actor, candidate, meaning_gain


class TestSecond(unittest.TestCase):
    def test_conditional_bayes_accuracy(self) -> None:
        rng = np.random.default_rng(4401)
        for _ in range(12):
            gap = rng.normal(size=(120,3))
            prior = rng.dirichlet(np.ones(6))
            score = np.zeros(120)
            for sign in (1,-1):
                weighted = probability(sign*gap)*prior
                z = weighted.sum(1)
                posterior = (weighted/z[:,None]).reshape(-1,2,3)
                score += z*posterior.sum(1).max(1)
            inc = score-prior.reshape(2,3).sum(0).max()
            self.assertGreaterEqual(inc.min(),-1.e-14)
            np.testing.assert_allclose(meaning_gain(gap,prior),inc,atol=1.e-14,rtol=0.)

    def test_first_cannot_reorder_meanings(self) -> None:
        p = np.tile([.2,.25,.05],2)
        x = np.random.default_rng(9).normal(size=(120,3))
        self.assertLess(meaning_gain(x,p).max(),1.e-14)
        self.assertEqual(candidate(x,p)[0], int(gain(x,p).round(10).argmax()))

    def test_second_can_change_but_no_future_receipt(self) -> None:
        proposed, original = actor('target'), actor('joint')
        pts = list(range(16))
        rng = np.random.default_rng(4407)
        for person in (original,proposed):
            person.begin('a')
        found = False
        for t in range(4):
            x = rng.uniform(-.5,.5,(16,3))
            a,b = proposed.choose(x,pts),original.choose(x,pts)
            if t==0:
                self.assertEqual(a,b)
            if t==1:
                found = a[0]!=b[0]
            if t>1:
                self.assertEqual(a,b)
            np.testing.assert_array_equal(proposed.post,original.post)
            if a[2]:
                for person in (original,proposed):
                    person.update(x[a[0][1]]-x[a[0][0]],t%2)
        self.assertTrue(found)

    def test_margin_comparison(self) -> None:
        gaps = np.array([[1.,1.,1.],[1.,-.5,.3]])
        prior = np.r_[.46,.40,.14,0.,0.,0.]
        self.assertGreater(gain(gaps,prior)[1],gain(gaps,prior)[0])
        self.assertAlmostEqual(meaning_gain(gaps,prior)[0],0.)
        self.assertGreater(meaning_gain(gaps,prior)[1],.30)

    def test_validation(self) -> None:
        with self.assertRaises((ValueError,RuntimeError)):
            meaning_gain(np.ones((120,3)),np.ones(6))
        with self.assertRaises((ValueError,RuntimeError)):
            actor('random')


class TestMaps(unittest.TestCase):
    def test_previous_name_changes_new_name(self) -> None:
        for mode in ('linked','free'):
            model = learner(mode)
            model.begin('a')
            for d in ([.8,.8,.8],[.8,-.8,-.8]):
                model.update(np.asarray(d),1)
            model.seal()
            model.begin('b')
            prior = model.post[:3]*2
            if mode=='free':
                np.testing.assert_allclose(prior,1./3.,atol=1.e-13,rtol=0.)
            else:
                self.assertLess(prior[0],.25)
                self.assertGreater(prior[1],1./3.)

    def test_multi_block_stability_and_independent_computation(self) -> None:
        for mode in ('linked','free','target','solo'):
            archive,table = learner(mode),learner(mode,True)
            rng = np.random.default_rng(44211)
            sealed = []
            for i in range(21):
                for student in (archive,table):
                    student.begin(str(i%3))
                for j in range(4):
                    pts = list(range(16))
                    x = rng.normal(size=(16,3))
                    a = archive.choose(x,pts)[:2]
                    b = table.choose(x,pts)[:2]
                    self.assertEqual(a,b)
                    if j<2:
                        for student in (archive,table):
                            student.update(x[a[0][1]]-x[a[0][0]],(i+j)%2)
                    np.testing.assert_allclose(archive.post,table.post,atol=1.e-12,rtol=0.)
                for student in (archive,table):
                    student.seal()
                sealed.append(archive.recall(i))
                for k,w in enumerate(sealed):
                    np.testing.assert_allclose(w,archive.recall(k),atol=1.e-12,rtol=0.)
            self.assertEqual(len(archive.blocks),4)

    def test_extra_name_rejected_before_mutation(self) -> None:
        model = learner('linked')
        for i in range(3):
            model.begin(str(i))
            model.update(np.ones(3),1)
            model.seal()
        with self.assertRaises((ValueError,RuntimeError)):
            model.begin('four')
        self.assertEqual(len(model.keys),3)
        self.assertIsNone(model.active)


if __name__=='__main__':
    unittest.main()
