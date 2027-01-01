"""Deterministic storage and isolation checks, no archives needed."""
import unittest

import numpy as np

from experiments.jetty_code import ORDER, render, schedule
from mqr.studies.jetty_code import Lexicon
from mqr.studies.jetty_register import Inbox, Registry, spin


class TestPersistent(unittest.TestCase):
    def setUp(self):
        self.args = ('student-1',('Keep blue and drop red.',))
        self.a = 'Take blue over red.'
        self.b = 'Take red over blue.'
        self.r = Registry(*self.args)

    def test_update(self):
        for t in range(3):
            self.assertEqual(self.r.offer(self.a,0,True),(int(t==2),True))
            self.r.settle(t==2)
            self.r = Registry.resume(self.r.pack(),*self.args)
        self.assertEqual(self.r.offer(self.b,1,True),(0,False))
        self.assertEqual(self.r.offer(self.a,0,True),(1,False))
        self.assertEqual(self.r.offer('Keep red and drop blue.',0,True),(0,False))

    def test_faults(self):
        self.r.offer(self.a,0,True)
        with self.assertRaises(ValueError):
            self.r.pack()
        with self.assertRaises(ValueError):
            self.r.offer(self.b,1,True)
        self.r.settle(True)
        with self.assertRaises(ValueError):
            self.r.settle(False)
        payload = self.r.pack()
        with self.assertRaises(ValueError):
            Registry.resume(payload,'other',())
        with self.assertRaises(ValueError):
            Registry.resume(payload[:-3],*self.args)

    def test_abstention(self):
        for _ in range(8):
            self.r.offer(self.a,1,False)
            self.r.settle(True)
        self.assertEqual(self.r.offer(self.a,1,True),(1,False))
        self.assertIsNone(next(iter(self.r.checks.values())).choice)

    def test_live_stream(self):
        x = Inbox()
        with self.assertRaises(ValueError):
            x.read(1)
        for t in range(77):
            x.receive(0,2.,1.)
            x.receive(1,3.,-1.)
            x.receive(0,1.,-1.)
            self.assertEqual(x.read(1),-1.)
            self.assertAlmostEqual(x.read(0),1/3)
            self.assertEqual(spin(*spin(2.,3.,t),-t),(2.,3.))

    def test_protocol_balance(self):
        for seed in range(15301,15333):
            seq = schedule(seed)
            self.assertEqual(len({frozenset(p) for p,_ in seq}),12)
            self.assertEqual(sum(s for p,s in seq[4:]),4)
            roles = {p[s] for p,s in seq}
            self.assertEqual(len(roles),4)
            self.assertFalse(any(p[1-s] in roles for p,s in seq))

    def test_instructions_place_the_requested_color_at_the_correct_word(self):
        messages = np.array([[1,0,1],[1,1,0],[0,0,0]])
        for sender in (0,1):
            for requested in (0,1):
                for side in (0,1):
                    goal = sender^requested
                    initial = render(messages,sender,requested,goal,side)
                    self.assertEqual((initial,1-initial)[side],requested)
                    with self.assertRaises(ArithmeticError):
                        render(messages,sender,requested,goal^1,side)

    def test_exact_projection(self):
        rng = np.random.default_rng(765)
        q = rng.normal(size=(len(ORDER),16))
        r = Lexicon('joint',q,rng.normal(size=16),ORDER)
        fitted = {}
        for p,side in schedule(15301)[:4]:
            self.assertGreater(r.publish(p,side),0.)
            fitted[r.index[p]] = 1-2*side
            for i,v in fitted.items():
                self.assertAlmostEqual(r.prior[i]+r.x[i]@r.w,v,places=12)
            with self.assertRaises(ValueError):
                r.publish(p,side)

    def test_words_suffice_under_fixed_convention(self):
        r = Lexicon('words',np.zeros((len(ORDER),8)),np.zeros(8),ORDER)
        lessons = schedule(15303)
        for pair,side in lessons[:4]:
            r.publish(pair,side)
        for pair,side in lessons[4:]:
            self.assertEqual(r.choose(pair),side)


if __name__=='__main__':
    unittest.main()
