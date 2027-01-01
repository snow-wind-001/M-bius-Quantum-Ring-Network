"""Offline checks for complete score-gap protection under single-bit feedback."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.buoy_guard import paid
from mqr.studies.buoy_guard import TopGuard, extend
from mqr.studies.buoy_query import WIDTH, Query, Reader, direction


def query(values: np.ndarray) -> Query:
    x = np.zeros((len(values),WIDTH))
    x[:,:values.shape[1]] = values
    return Query(np.arange(len(x)), x, False, 0)


def teach(reader: Reader, q: Query, **kwargs) -> dict:
    actions = -np.ones((len(q.indices),32),int)
    actions[0] = 1
    pick, _, _ = reader.offer(q,actions,0)
    return reader.settle(pick==0,**kwargs)


class BuoyGuardTests(unittest.TestCase):
    def test_paid_reconstruction_uses_only_committed_verdict(self) -> None:
        r = dict(candidates=[4,3,6],seen=[1,-1,-1],choice=3,correct=False,target=6)
        self.assertEqual([paid(r,i) for i in [4,3,6]], [True,False,False])
        self.assertTrue(paid(r | {'target':3}, 4))
        self.assertFalse(paid(r | {'correct':True}, 4))

    def test_protect_against_new_winner_outside_old_pair(self) -> None:
        q = query(np.eye(3))
        challenger = query(np.array([[0.,0.,1.],[0.,0.,-1.]]))
        for reader in [Reader(),TopGuard()]:
            teach(reader,q)
            before = q.features @ reader.w
            self.assertEqual(before.argmax(),0)
            for _ in range(6):
                teach(reader,challenger)
                now = q.features @ reader.w
                self.assertAlmostEqual(before[0]-before[1],now[0]-now[1])
                if isinstance(reader,TopGuard):
                    np.testing.assert_allclose(now-now[0],before-before[0],atol=1.e-12)
            self.assertEqual(now.argmax(), 0 if isinstance(reader,TopGuard) else 2)

    def test_scheduled_duplicate_admissions_cannot_make_system_singular(self) -> None:
        x = np.array([[1.,1.,1.],[0.,0.,1.],[0.,0.,1.],[-1.,-1.,1.]])
        q = query(x)
        reader = TopGuard(True)
        teach(reader,q,admit=True)
        for _ in range(9):
            result = teach(reader,q,admit=True)
            self.assertEqual(result['added'],0)
        self.assertEqual(len(reader.anchors),1)
        self.assertLess(result['drift'],1.e-12)
        self.assertEqual(reader.clock,10)

    def test_multiple_questions_restore_the_full_score_space(self) -> None:
        rng = np.random.default_rng(107)
        basis = []
        rows = []
        for _ in range(7):
            x = rng.normal(size=(4,12))
            rows.extend(x-x[0])
            basis.extend(extend(basis,x,0))
            q = np.stack(basis)
            np.testing.assert_allclose(q @ q.T,np.eye(len(q)),atol=1.e-12)
            g = rng.normal(size=12)
            d = direction(g,list(rng.normal(size=(5,12))),basis)
            np.testing.assert_allclose(np.stack(rows) @ d,0.,atol=1.e-10)
        self.assertEqual(len(basis),12)
        self.assertLess(np.linalg.norm(d),1.e-11)

    def test_fixed_control_not_a_signal_in_the_online_policy(self) -> None:
        for reader in [TopGuard(),TopGuard(True)]:
            q = query(np.eye(2))
            with self.assertRaises(ValueError):
                teach(reader,q,**({} if reader.fixed_clock else {'admit':True}))
            self.assertEqual(reader.clock,0)
            reader.settle(True,**({'admit':True} if reader.fixed_clock else {}))
            self.assertEqual(reader.clock,1)
            with self.assertRaises(ValueError):
                reader.settle(True)


if __name__=='__main__':
    unittest.main()
