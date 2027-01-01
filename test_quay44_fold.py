"""Check real-number equivalence numerically, including failed admission recovery."""
import unittest

import numpy as np

from mqr.studies.quay44_fold import Foldable
from mqr.studies.quay44_memory import learner


class TestFold(unittest.TestCase):
    def test_continuation_bills_only_new_games(self) -> None:
        from analysis.quay44_fold_score import continuation_ledger

        def game(review: bool) -> dict:
            events = []
            for i in range(8):
                buy = not review and i < 2
                events.append(dict(buy=buy, bit=1 if review or buy else None, act=1,
                                   change=[.2,0,0], ns=[10,20,30], calls=int(buy or review)))
            return dict(events=events, review=review)

        record = dict(lessons=[{} for _ in range(18)] + [
            dict(post=[1/6]*6, paid=2, bytes=[2352,2400,2352]) for _ in range(9)],
            games=[game(i%4 == 3) for i in range(12)], peaks=[2496,2544,2496])
        stats = continuation_ledger([record])
        self.assertEqual((stats['games'], stats['actions'], stats['calls']), (12,96,42))
        self.assertEqual((stats['paid'], stats['review']), ([18,18],[24,24]))
        self.assertEqual((stats['peak'], stats['last']), (2496,2352))
        self.assertEqual(len(stats['mean_closing_posterior']), 9)
        record['lessons'][-1]['paid'] += 1
        with self.assertRaises(AssertionError):
            continuation_ledger([record])

    def test_identical_next_prior_is_insufficient(self) -> None:
        s = Foldable()
        for k in range(3):
            s.begin(str(k))
            s.update(np.array([.2,-.1,.4]),1)
            s.seal()
        s.begin('1')
        s.update(np.array([.1,.25,-.08]),0)
        from mqr.studies.quay44_memory import likelihood
        prior,current,total,previous = s.proposal(likelihood(s.cards))
        delta = 1.e-7*np.r_[1.,-1.,np.zeros(25)]
        changed = total-16*4*delta
        np.testing.assert_allclose(.8*current+.05*total/4,
                                   .8*(current+delta)+.05*changed/4,atol=1.e-15,rtol=0.)
        self.assertTrue(s.admission(prior,current,total,previous))
        self.assertFalse(s.admission(prior,current+delta,changed,previous))
        self.assertFalse(s.admission(prior,current,total*np.nan,previous))
        self.assertFalse(s.admission(prior,current,total,(previous[0]+delta,previous[1])))

    def run_path(self, reject: bool) -> None:
        rng = np.random.default_rng(4440)
        a,b,c = Foldable(),learner('linked'),learner('linked',True)
        check = a.admission
        for i in range(40):
            if reject and i==24:
                a.admission = lambda *args:False
            else:
                a.admission = check
            for student in (a,b,c):
                student.begin(str(i%3))
            for k in range(2+(i%3)):
                delta = rng.uniform(-1.,1.,3)
                for student in (a,b,c):
                    student.update(delta,(i+k)%2)
            for student in (a,b,c):
                student.seal()
            if i<24 or (reject and i==24):
                self.assertIsNone(a.rolling)
                self.assertEqual(len(a.messages),i//6+1)
            else:
                self.assertEqual(a.folded_at,25+int(reject))
                self.assertEqual(len(a.messages),0)
                self.assertEqual(a.memory(),(1+i//6)*384+432)
                with self.assertRaises(IndexError):
                    a.message(0)
            for other in (b,c):
                np.testing.assert_allclose(a.next_map(),other.next_map(),atol=1.e-12,rtol=0.)
                for j in range(i+1):
                    np.testing.assert_allclose(a.recall(j),other.recall(j),atol=1.e-12,rtol=0.)
        self.assertEqual(a.attempts,1+int(reject))

    def test_verified_release(self) -> None:
        self.run_path(False)

    def test_rejected_state_still_learns(self) -> None:
        self.run_path(True)
