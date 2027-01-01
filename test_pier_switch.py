"""Check the authority handoff, teaching-time blindness and lexical teacher."""
from __future__ import annotations

import unittest
import numpy as np

from experiments.pier_rules import curriculum
from analysis.pier_rules_score import answers
from mqr.studies.pier_switch import Relay
from mqr.studies.quay_memory import text_key
from mqr.studies.loom_filter import unit


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(353)
        self.options = self.rng.normal(size=(28,12))
        self.s = Relay(np.arange(6),{(0,1):text_key(np.eye(6)[0],np.eye(6)[1])})
        self.s.listen((0,1))

    def test_posterior_survives_takeover(self):
        s = self.s
        p = s.belief.pi
        p[:] = np.array([.6]+[.05]*8)
        self.assertTrue(s.fallback())
        before = p.copy()
        s.propose(self.options[0])
        j = s.select(self.options,35)
        np.testing.assert_allclose(s.pending[1][2],s.belief.predict(unit(self.options[j]))[2])
        np.testing.assert_array_equal(s.belief.pi,before)
        self.assertIs(s.belief.pi,p)
        s.settle(True)
        self.assertEqual(s.paid,1)
        self.assertTrue((p>0.).all())
        np.testing.assert_allclose(s.w,s.memory.preview(unit(s.belief.m[0])).value)
        s.seal()
        self.assertFalse(s.fallback())
        self.assertFalse(s.listen((0,1)))
        self.assertFalse(s.propose(self.options[0])[1])

    def test_error_does_not_drop_hypotheses(self):
        s = self.s
        s.belief.pi[:] = [.6]+[.05]*8
        p = s.belief.pi.copy()
        with self.assertRaises(ValueError):
            s.select(self.options,1)
        np.testing.assert_array_equal(s.belief.pi,p)

    def test_threshold_crossing(self):
        s = self.s
        s.belief.pi[:] = [.4]+[.075]*8
        for _ in range(5):
            s.propose(self.options[0])
            s.settle(None)
        s.belief.m[0] = unit(self.options[0])*10.
        self.assertFalse(s.propose(self.options[0])[1])
        s.settle(None)
        s.belief.pi[:] = [.2]+[.1]*8
        self.assertTrue(s.propose(self.options[0])[1])

    def test_rule_curriculum(self):
        for seed in (3,159,611):
            tasks = curriculum(seed)
            self.assertEqual(len(set((r[1],r[2]) for r in tasks)),12)
            self.assertEqual(len({x for words,*_ in tasks for x in words}),24)
        np.testing.assert_array_equal(answers(np.array([0,-1])),[True,False,True,False])
        np.testing.assert_array_equal(answers(np.array([1,-10])),[False,False,True,True])
        self.assertFalse(answers(np.zeros(2)).any())


if __name__=='__main__':
    unittest.main()
