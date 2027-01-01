"""Deterministic tests of function transfer, finite protection and reversible routing."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.shore_agent import Student, Skill, library
from mqr.studies.shore_dialogue import Dialogue
from mqr.studies.shore_route import Routed
from mqr.studies.shore_sleep import Resting, Reversible

X = np.eye(64)


def ready(p):
    for i in range(8):
        p.observe(90 if i%2 else 1)
    return p


class TestRouting(unittest.TestCase):
    def test_composition_is_order_sensitive(self):
        a,b = np.roll(np.arange(8),3),np.array([2,1,0,3,4,5,6,7])
        z,paths = library([('a',a),('b',b)])
        self.assertFalse(np.array_equal(a[b],b[a]))
        np.testing.assert_array_equal(z[paths.index(('a','b'))],b[a])
        self.assertEqual(len(z),len(set(map(tuple,z))))
        p = Skill.begin([],2)
        self.assertEqual(p.maps.shape,(0,8))
        np.testing.assert_array_equal(p.posterior()[0],np.full((8,8),.125))

    def test_billing_only_after_action(self):
        s = ready(Student())
        request = s.offer('k',X[0],1,False,(0,99))
        self.assertTrue(request.buy)
        before = s.weights.copy()
        with self.assertRaises(ValueError):
            s.settle(1)
        with self.assertRaises(ValueError):
            s.offer('j',X[1],2,False,(0,99))
        self.assertEqual(s.paid,0)
        s.settle(None,skip=True)
        np.testing.assert_array_equal(s.weights,before)
        self.assertEqual((s.moves,s.paid),(1,0))
        with self.assertRaises(ValueError):
            s.settle(True)

    def test_protect_shared_response(self):
        for mode in ('compose','free'):
            s = ready(Student(mode))
            s.offer('k',X[0],1,False,(0,99))
            s.settle(True)
            old = s.read('k')
            s.offer('other',X[0]+X[1],0,False,(0,99))
            s.settle(False)
            delta = abs(old-s.read('k')).max()
            self.assertLess(delta,1.e-12) if mode=='compose' else self.assertGreater(delta,.001)

    def test_near_collinear_abort(self):
        rotated,_ = np.linalg.qr(np.random.default_rng(597).normal(size=(64,64)))
        for basis in (X,rotated):
            s = Student()
            s.activate('0',basis[0])
            for j in range(1,10):
                saved = deepcopy(s)
                try:
                    s.activate(str(j),basis[j-1]+1.e-4*basis[j])
                except (ArithmeticError,ValueError):
                    self.assertEqual(s.active,saved.active)
                    self.assertEqual(list(s.names),list(saved.names))
                    self.assertEqual(list(s.book),list(saved.book))
                    np.testing.assert_array_equal(s.weights,saved.weights)
                    break
                np.testing.assert_allclose(s.read(str(j)),s.book[str(j)].posterior()[0],atol=1.e-8,rtol=0)
            else:
                self.fail('Unsafe basis was accepted')

    def test_failed_write_cannot_promote(self):
        p = Routed('sparse')
        for i in range(4):
            p.activate(str(i),X[i])
        old = deepcopy(p)
        with patch.object(Student,'_write',side_effect=ArithmeticError):
            with self.assertRaises(ArithmeticError):
                p.activate('4',X[4])
        for f in ('promoted','usage','trust','active','changes'):
            self.assertEqual(getattr(p,f),getattr(old,f))
        np.testing.assert_array_equal(p.weights,old.weights)

    def test_rollback_paid_observation(self):
        s = ready(Student())
        s.offer('k',X[0],1,False,(0,99))
        with patch.object(Student,'_write',side_effect=ArithmeticError):
            with self.assertRaises(ArithmeticError):
                s.settle(True)
        self.assertEqual((s.paid,s.moves,s.book['k'].wins.sum()),(0,0,0))
        s.settle(True)
        self.assertEqual((s.paid,s.moves),(1,1))

    def test_distinct_meaning_receipt(self):
        d = ready(Dialogue())
        d.activate('k',X[0])
        k = d.book['k']
        k.receipts[0],k.wins[0,1] = 5,5
        d._write('k',k.posterior()[0],0)
        old = d.weights.copy()
        for skip in (True,False):
            out = d.decide('k',X[0],0,'close',-.01,(0,99))
            self.assertEqual(out.reason,'meaning')
            d.settle(None if skip else False,skip=skip)
            self.assertEqual(d.paid,int(not skip))
        np.testing.assert_array_equal(old,d.weights)
        self.assertEqual(k.receipts[0],5)
        self.assertEqual(d.votes,{'close':1})
        self.assertGreater(d.belief('close',-.01),0)

    def test_reversible_memory_and_continued_updates(self):
        keep,compact = ready(Routed('dense')),ready(Reversible())
        for i in [0,1,2,3,4,1,3,2,0,4,5,2]:
            for p in (keep,compact):
                ask = p.offer(str(i),X[i],i,False,(0,99))
                p.settle(bool(i%2) if ask.buy else None)
            np.testing.assert_array_equal(keep.weights,compact.weights)
            self.assertEqual(keep.trust,compact.trust)
            self.assertEqual(keep.paid,compact.paid)
        dormant = compact.book['1']
        self.assertIsInstance(dormant,Resting)
        with self.assertRaises(RuntimeError):
            dormant.posterior()
        self.assertGreater(compact.wakes,0)


if __name__=='__main__':
    unittest.main()
