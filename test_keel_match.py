"""Test exact clocks, isolation and width of the E16 matched controls."""
from __future__ import annotations

import unittest

import numpy as np

from experiments import keel_play
from experiments.keel_match import ACTIVE_QUOTA, ARMS, FIXED_QUOTA, HORIZON, Matched, play
from mqr.studies.keel_agent import Coach, LanguageRow


def semantic(text: str) -> LanguageRow:
    return LanguageRow.build(.6,np.ones(32))


def schedule(mode: str, phase: int, quota: int, repeated: bool = True) -> list:
    agent = Matched(semantic,mode,phase,quota)
    # On the new-key branch also withhold the history. Missing inputs must
    # trigger uncertainty even for a confident pretrained direction.
    if repeated:
        for p in range(8):
            agent.observe(p)
    results = []
    for t in range(HORIZON):
        # Every query is submitted before revealing the teacher's preferred index 0.
        text = 'same' if repeated else str(t)
        offer = agent.offer(text,'s',(8,9))
        agent.settle(offer.choice==0 if offer.buy else None)
        results.append(int(offer.buy))
    if agent.paid!=sum(results):
        raise AssertionError('Billed and selected counts disagree')
    return results


class MatchedTests(unittest.TestCase):
    def test_private_binding(self):
        self.assertIs(keel_play.Coach,Coach)
        self.assertIs(play.__globals__['Coach'],Matched)
        self.assertIs(keel_play.play.__code__,play.__code__)

    def test_all_widths(self):
        for arm in ARMS:
            m = Matched(semantic,arm,0,172)
            self.assertEqual(len(m.delay.rows),2 if arm=='even_small' else 8)
            self.assertEqual(m.alone,arm in ('fixed_alone','front_alone','front_shared_switch'))

    def test_exact_cost(self):
        for mode in ACTIVE_QUOTA+FIXED_QUOTA:
            for phase in range(4):
                q = (128,143,219,512)[phase]
                a = schedule(mode,phase,q)
                self.assertEqual(sum(a),q)
                if not mode.startswith('even'):
                    self.assertTrue(all(a[i] for i in range(HORIZON) if (i+phase)%4==0))

    def test_no_schedule_leakage(self):
        baseline = schedule('front_a',3,184)
        for mode in ACTIVE_QUOTA:
            if mode.startswith('front'):
                self.assertEqual(schedule(mode,3,184,False),baseline)
        self.assertEqual(schedule('even_small',3,184),schedule('even_a',3,184,False))

    def test_reserve_and_uncertainty(self):
        for q in (128,177,512):
            a = schedule('adapt_a',0,q,False)
            self.assertEqual(sum(a),q)
            self.assertEqual(a,schedule('front_a',0,q,False))
        self.assertNotEqual(schedule('adapt_a',2,160),schedule('front_a',2,160))

    def test_text_clock(self):
        a = Matched(semantic,'address',0)
        for p in range(8):
            a.observe(p)
        for key in ('one','two','one','three'):
            req = a.offer(key,'s',(8,9))
            a.settle(req.choice==0 if req.buy else None)
        self.assertEqual(a.clock,{'one':2,'two':2,'three':3})

    def test_invalid_reserve(self):
        for budget in (0,127,513):
            with self.assertRaises(ValueError):
                Matched(semantic,'front_prior',1,budget)


if __name__=='__main__':
    unittest.main()
