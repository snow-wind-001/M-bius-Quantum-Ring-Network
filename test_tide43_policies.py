"""Offline invariants for actual payment rules and source adaptation in E43."""
import unittest

import numpy as np

from analysis.crossing42_stream import vote
from analysis.tide43_intervals import interval
from experiments import tide43_switch as switch
from mqr.studies.crossing42_student import probability
from mqr.studies.tide43_adjoint import Adjoint, evidence
from mqr.studies.tide43_mixture import MODES, Recall
from mqr.studies.tide43_short import Parallel, Reset, ShortRecall
from mqr.studies.tide43_student import Votes


class SourceTests(unittest.TestCase):
    def test_backward_identity(self):
        rng = np.random.default_rng(431)
        cards = []
        path = np.eye(6)
        for step in range(9):
            np.testing.assert_allclose(evidence(cards),path.sum(axis=0),rtol=1.e-13,atol=1.e-17)
            cards.append(rng.normal(size=3))
            q = probability(cards[-1])
            path = (.997*np.diag(q)+.0005*np.outer(np.ones(6),q))@path
        with self.assertRaises(ValueError):
            evidence(cards)

    def test_identical_online_actions_with_only_one_active_distribution(self):
        rng = np.random.default_rng(432)
        for mode in MODES:
            actors = (Recall(mode),Adjoint(mode),Adjoint(mode,direct=True))
            for i in range(15):
                for s in actors:
                    s.begin(str(i%3))
                    np.testing.assert_array_equal(s.p,np.zeros(3))
                for j in range(16):
                    x = rng.normal(size=(16,3))
                    answers = [s.choose(x,list(range(16))) for s in actors]
                    for a in answers[1:]:
                        self.assertEqual(a[:3],answers[0][:3])
                    ij,act,buy,info = answers[0]
                    if buy:
                        for s in actors:
                            s.update(x[ij[1]]-x[ij[0]],(i+j)%2)
                        for s in actors[1:]:
                            np.testing.assert_allclose(s.post,actors[0].post,rtol=0.,atol=1.e-11)
                            np.testing.assert_allclose(s.update_credit(),actors[0].credit,
                                                       rtol=0.,atol=1.e-11)
                for s in actors:
                    s.seal()
                    self.assertGreaterEqual(s.minimum,.75-1.e-7)
                for s in actors[1:]:
                    self.assertEqual(len(s.blocks),i//6+1)
                    np.testing.assert_allclose(s.credit,actors[0].credit,rtol=0.,atol=1.e-11)
                    for k in range(i+1):
                        np.testing.assert_allclose(s.recall(k),actors[0].recall(k),atol=1.e-11)
            self.assertEqual(actors[0].peak-actors[1].peak,168)

    def test_first_answer_cannot_identify_source(self):
        s = Recall()
        for j in range(8):
            s.begin('x')
            w = s.credit.copy()
            s.update(np.array([.4,-.3,.2]),j%2)
            np.testing.assert_allclose(s.credit,w,atol=1.e-14,rtol=0.)
            s.update(np.array([-.1,.8,.4]),1)
            s.seal()

    def test_missing_earlier_archive_is_untestable(self):
        a,b = Recall(),Recall('no_old')
        for j in range(6):
            for s in (a,b):
                s.begin(str(j%3))
                s.update(np.array([.7,.2,-.1]),0)
                s.update(np.array([.7,-.2,.1]),j%2)
                s.seal()
                self.assertAlmostEqual(s.credit[1],s.credit[2],places=12)
            np.testing.assert_array_equal(a.credit,b.credit)
        self.assertGreater(np.linalg.norm(a.options('0')[1]-b.options('0')[1]),.1)

    def test_new_names_do_not_leak_the_mapping(self):
        for seed in switch.SEEDS:
            for i,(normal,changed) in enumerate(zip(switch.tasks(seed,False),switch.tasks(seed))):
                self.assertEqual(normal[0],changed[0])
                self.assertEqual(normal[1][::2],changed[1][::2])
                self.assertEqual(normal[1][1]!=changed[1][1],3<=i<6)


class StoppingTests(unittest.TestCase):
    def test_tallies_match_same_evidence_reference(self):
        rng = np.random.default_rng(433)
        names = ['one','two','three']*4
        learner = Votes()
        cards = []
        for i,key in enumerate(names):
            learner.begin(key)
            points = list(reversed(range(16)))
            cards.append([])
            for j in range(16):
                menu = rng.integers(-1,2,size=(16,3)).astype(float)
                ij,_,buy,_ = learner.choose(menu,points)
                if buy:
                    d = menu[ij[1]]-menu[ij[0]]
                    learner.update(d,j%2)
                    cards[-1].append((d,j%2,1))
                    expected = vote(cards,names[:i+1])
                    np.testing.assert_array_equal(expected.tracks[-1][-1],learner.post)
            learner.seal()
            np.testing.assert_array_equal(expected.old[-1][-1],learner.recall(i))

    def test_hard_lock_does_not_imply_correctness(self):
        s = Votes()
        s.shared['a'] = np.array([2,1,1])
        x = np.tile(np.arange(16.)[:,None],(1,3))
        s.begin('a')
        ij,_,buy,_ = s.choose(x,list(range(16)))
        self.assertTrue(buy)
        s.update(x[ij[1]]-x[ij[0]],0)
        self.assertEqual(s.post.argmax(),3)
        for _ in range(15):
            _,_,buy,gain = s.choose(x,list(range(16)))
            self.assertFalse(buy)
            self.assertEqual(gain,0.)
        s.seal()
        self.assertEqual(s.shared['a'].argmax(),0)

    def test_bounded_questions_even_when_uninformative(self):
        for s in (ShortRecall(),Parallel(),Reset('solo')):
            s.begin('a')
            x = np.zeros((16,3))
            for j in range(16):
                _,_,buy,_ = s.choose(x,list(range(16)))
                self.assertEqual(buy,j<4)
                if buy:
                    s.update(x[0],0)
            s.seal()
            self.assertEqual(s.checked,0)
            self.assertEqual(s.choose(x,list(range(16)),0)[2],False)

    def test_two_purchases_cannot_be_skipped_by_confidence(self):
        s = ShortRecall()
        s.begin('abc')
        s.post = np.array([.995]+[.001]*5)
        for j in range(3):
            _,_,buy,_ = s.choose(np.zeros((16,3)),list(range(16)))
            self.assertEqual(buy,j<2)
            if buy:
                s.update(np.zeros(3),1)

    def test_integer_order_interpolation_at_zero(self):
        values = np.arange(2501)-2437
        values[2438] = 0
        a = interval(values,54)
        self.assertEqual(a[2],0.)
        np.testing.assert_allclose(a[1:],np.quantile(values[1:],[.025,.975])/54,atol=1.e-13)


if __name__=='__main__':
    unittest.main()
