"""Invariants of E32C paired prior interventions, with no model calls."""

import unittest

import numpy as np

from mqr.studies.loom_ablate import DirectionControl, by_block, perfect, scrambled
from mqr.studies.loom_bank import Axis


class AddressIsolation(unittest.TestCase):
    def test_shuffle_changes_membership_but_keeps_totals(self):
        raw = perfect()
        out = scrambled(raw,32305)
        np.testing.assert_array_equal(out,scrambled(raw,32305))
        for ids in by_block():
            a,b = raw[ids],out[ids]
            np.testing.assert_array_equal(np.sort(a),np.sort(b))
            self.assertFalse(np.array_equal(a[:,None]==a,b[:,None]==b))

    def test_unseen_direction_is_isotropic(self):
        student = DirectionControl(perfect(),True,False)
        c,n = student.prior((0,1))
        np.testing.assert_array_equal(c,np.eye(12))
        self.assertEqual(n,[0,0])

    def test_rotation_only(self):
        lookup = perfect()
        x = DirectionControl(lookup,False,False)
        y = DirectionControl(lookup,True,False)
        key = (int(by_block()[0][0]),int(by_block()[1][0]))
        for k,word in enumerate(key):
            index = lookup[word]
            for s in (x,y):
                axis = Axis()
                for _ in range(3):
                    axis.add(np.eye(6)[(index+1)%6])
                s.axes[k,index] = axis
        a,n = x.prior(key)
        b,m = y.prior(key)
        self.assertEqual(n,m)
        np.testing.assert_allclose(np.linalg.eigvalsh(a),np.linalg.eigvalsh(b))
        self.assertFalse(np.allclose(a,b))
        for j,word in enumerate(key):
            self.assertEqual(np.diag(b)[6*j:6*j+6].argmax(),lookup[word])

    def test_forced_receipts_only(self):
        key = tuple(int(ids[0]) for ids in by_block())
        student = DirectionControl(perfect(),True,True)
        x = np.ones(12)
        self.assertFalse(student.propose(key,x,False)[1])
        student.settle(None)
        self.assertEqual(student.paid,0)
        self.assertTrue(student.propose(key,x,True)[1])
        student.settle(True)
        self.assertEqual(student.paid,1)
        self.assertTrue(student.changing)


if __name__ == '__main__':
    unittest.main()
