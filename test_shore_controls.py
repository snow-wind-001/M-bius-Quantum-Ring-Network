"""Offline checks for matched interventions and the combined interpretation learner."""
import unittest

import numpy as np

from experiments.shore_cross import Comparison, factorized
from mqr.studies.shore_agent import Student
from mqr.studies.shore_dialogue import CompactDialogue, FullDialogue


class TestControls(unittest.TestCase):
    def test_marginals_before_and_after(self):
        first = np.arange(1,65,dtype=float).reshape(8,8)
        first /= first.sum(1,keepdims=True)
        wins = np.zeros_like(first)
        np.testing.assert_allclose(factorized(first,wins),first)
        wins[4,2] = 1
        new = factorized(first,wins)
        np.testing.assert_allclose(new[np.arange(8)!=4],first[np.arange(8)!=4])
        self.assertGreater(new[4,2],first[4,2])

    def test_first_action_is_matched(self):
        p = Student()
        child = Comparison(p)
        for j in range(8):
            child.observe(j)
        a = child.offer('test',np.eye(64)[0],0,False,(0,99))
        self.assertEqual(child.observed,[(a.choice,a.choice,True)])
        child.settle(True)
        self.assertEqual(child.first_drift,[0.])
        self.assertEqual(p.names,{})

    def test_joint_repeated_switches(self):
        a,b = FullDialogue(),CompactDialogue()
        for x in (a,b):
            for i in range(8):
                x.observe(98 if i==7 else i)
        for i in range(120):
            offers = []
            for x in (a,b):
                k = i%6
                o = x.decide(str(k),np.eye(64)[k],0,'near',1.,(0,99))
                offers.append(o)
                x.settle(bool(o.choice) if o.buy else None)
            self.assertEqual(offers[0],offers[1])
            self.assertEqual(a.votes,b.votes)
            self.assertEqual(a.paid,b.paid)
            np.testing.assert_array_equal(a.weights,b.weights)
        self.assertGreater(b.wakes,0)
        self.assertGreater(sum(b.votes.values()),0)


if __name__=='__main__':
    unittest.main()
