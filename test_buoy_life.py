"""Offline E14 readout lifecycles on signed synthetic actions, with one paid row per offer."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.buoy_life import uniform
from mqr.studies.buoy_life import PATHS, POLICIES, Pool, address, paths, select
from mqr.studies.buoy_query import DIM, WIDTH, Query, tokenize


def question(start: int = 0) -> Query:
    x = np.zeros((2, WIDTH))
    x[0,start] = x[1,start+1] = 1.
    return Query(np.array([41, 7]), x, False, 41)


def actions() -> np.ndarray:
    return np.tile(np.array([[1],[-1]]),(1,32))


A = ('blue', 'nested', 'x')
B = ('zebra',)
C = ('另', '一个', '地址')


def apply(pool: Pool, key: tuple, target: int, q: Query | None = None) -> tuple:
    """The student receives only correctness of its own action, including monitor windows."""
    pick,a,row = pool.offer(key, q or question(),actions(),12)
    if row is None:
        raise AssertionError('Expected a paid trial')
    verdict = bool(a[row] == target)
    return pick,*pool.settle(verdict)


class PoolTests(unittest.TestCase):
    def test_exact_address_masks_names_but_preserves_word_counts(self) -> None:
        terms = ('apple','banana','pear','mango')
        a = address('Now use Apple and Banana, drop Pear or Mango now.',terms)
        b = address('Drop banana or mango. NOW use pear and apple, now!',terms)
        self.assertEqual(a,b)
        self.assertEqual(a.count('now'),2)
        self.assertNotEqual(a,address('Now use Apple and Banana, drop Pear or Mango.',terms))
        self.assertNotEqual(a,address('Now avoid Apple and Banana, drop Pear or Mango now.',terms))

    def test_heads_change_only_the_last_word_history_group(self) -> None:
        text = 'Pick silver, drop copper.'
        titles = [{'silver'},{'copper'}]
        q = Query(np.array([1,0]),np.ones((2,WIDTH)),False,1)
        s = np.zeros((len(tokenize(text)),5,DIM))
        for k in range(2,5):
            s[1,k,k] = 2.
        heads = paths(q,text,s,titles)
        self.assertEqual(set(heads),set(PATHS))
        for k,name in enumerate(('write','local','late'),2):
            self.assertEqual(np.flatnonzero(heads[name][1]).tolist(),[k])
            self.assertGreater(heads[name][1,k],0.)
            np.testing.assert_allclose(heads[name][0],-heads[name][1])
            self.assertAlmostEqual(np.linalg.norm(heads[name]),np.sqrt(2/5))
        for name in PATHS:
            new = select(q,heads,name)
            np.testing.assert_array_equal(new.indices,q.indices)
            np.testing.assert_array_equal(new.features[:,:-DIM],q.features[:,:-DIM])
            np.testing.assert_array_equal(new.features[:,-DIM:],heads[name])
        self.assertFalse(heads['direct'].any())
        np.testing.assert_array_equal(select(q,heads,'product').features,q.features)
        with self.assertRaises(ValueError):
            paths(q,text,s[:-1],titles)
        with self.assertRaises(ValueError):
            paths(Query(q.indices,q.features,True,0),text,s,titles)

    def test_four_teaching_four_frozen_monitors_then_expand(self) -> None:
        pool = Pool('grow')
        for _ in range(4):
            pick,state,step = apply(pool,A,-1)
            self.assertEqual((pick,state),(0,'teach'))
            self.assertGreater(step,0.)
        reference = pool.pending[A].reader
        w = reference.w.copy()
        self.assertGreater(w[1],w[0])
        np.testing.assert_array_equal(pool.weights(A),np.zeros(WIDTH))
        for i,y in enumerate([-1,1,-1,-1]):
            pick,state,step = apply(pool,A,y)
            self.assertEqual((pick,state,step),(0,'monitor' if i<3 else 'expand',0.))
            self.assertEqual(reference.clock,4)
            np.testing.assert_array_equal(reference.w,w)
        self.assertEqual((pool.links,pool.last,pool.paid),({A:1},1,8))
        self.assertEqual(len(pool.pending),0)
        np.testing.assert_array_equal(pool.weights(A),w)
        self.assertFalse(np.shares_memory(pool.weights(A),reference.w))
        self.assertEqual(pool.resident(),2*WIDTH*8)
        self.assertEqual(pool.peak,pool.resident())
        picked,_,ticket = pool.offer(A,question(),actions(),1)
        self.assertEqual((picked,ticket,pool.paid),(1,None,8))

    def test_frozen_zero_beats_tied_shadow_and_wakes_for_free(self) -> None:
        pool = Pool('grow')
        for _ in range(8):
            _,state,_ = apply(pool,C,1)
        self.assertEqual(state,'freeze')
        self.assertEqual((pool.links[C],len(pool.vectors)),(0,1))
        for _ in range(3):
            self.assertEqual(pool.offer(C,question(),actions(),3)[2],None)
        self.assertEqual(pool.paid,8)
        with self.assertRaises(ValueError):
            pool.settle(False)

    def test_reject_rolls_back_to_base_and_restarts_at_zero(self) -> None:
        pool = Pool('grow')
        for _ in range(8):
            apply(pool,A,-1)
        base = pool.weights(A).copy()
        for y in [1]*4+[1,-1,1,-1]:
            _,state,_ = apply(pool,C,y)
        self.assertEqual(state,'reject')
        self.assertNotIn(C,pool.pending)
        self.assertNotIn(C,pool.links)
        self.assertEqual((pool.paid,pool.last,len(pool.vectors)),(16,1,2))
        np.testing.assert_array_equal(pool.weights(C),base)
        self.assertEqual(apply(pool,C,1)[:2],(1,'teach'))
        self.assertEqual(pool.pending[C].reader.clock,1)
        self.assertEqual(len(pool.pending[C].monitor),0)
        np.testing.assert_array_equal(pool.weights(A),base)

    def test_reuse_links_without_copy_and_dormant_return(self) -> None:
        pool = Pool('grow')
        for key,target,want in ((A,-1,'expand'),(B,-1,'reuse'),(C,1,'freeze')):
            for _ in range(8):
                _,event,_ = apply(pool,key,target)
            self.assertEqual(event,want)
        self.assertEqual(pool.links,{A:1,B:1,C:0})
        self.assertIs(pool.weights(A),pool.weights(B))
        self.assertEqual(pool.last,0)
        self.assertEqual(pool.offer(A,question(),actions(),0)[0],1)
        self.assertEqual(pool.last,1)
        self.assertEqual((pool.paid,len(pool.vectors)),(24,2))

    def test_late_candidate_does_not_enter_partly_observed_monitor(self) -> None:
        pool = Pool('grow')
        for _ in range(5):
            apply(pool,A,-1)
        for _ in range(8):
            apply(pool,B,-1)
        self.assertEqual(pool.links[B],1)
        self.assertEqual(pool.pending[A].base,0)
        for _ in range(3):
            choice,event,_ = apply(pool,A,-1)
            self.assertEqual(choice,0)
        self.assertEqual(event,'expand')
        self.assertEqual(pool.links,{A:2,B:1})

    def test_rapid_reuse_requires_three_informative_perfect_trials(self) -> None:
        for count in (2,3):
            pool = Pool('rapid')
            for _ in range(8):
                apply(pool,A,-1)
            for i in range(4):
                a = actions() if i<count else np.ones((2,32),dtype=int)
                _,choice,row = pool.offer(B,question(),a,4)
                self.assertEqual(int(choice[row]),-1 if i<count else 1)
                event,_ = pool.settle(True)
            self.assertEqual(event,'reuse' if count>=3 else 'teach')
            self.assertEqual(pool.paid,12)

    def test_same_active_ticket_across_all_policies_and_full_bill(self) -> None:
        rng = np.random.default_rng(218019)
        paths_by_policy = {mode:Pool(mode) for mode in POLICIES}
        expected = {'shared':12,'four':4,'eight':8,'rapid':8,'grow':8}
        for _ in range(12):
            a = actions()
            a[1,rng.choice(32,17,replace=False)] = 1
            ticket = uniform(a,rng)
            self.assertNotEqual(a[0,ticket],a[1,ticket])
            for mode,pool in paths_by_policy.items():
                _,out,k = pool.offer(B,question(),a,ticket)
                if k is not None:
                    self.assertEqual(k,ticket)
                    if pool.shared:
                        np.testing.assert_array_equal(pool.shared.pending[2],a[:,ticket])
                    pool.settle(bool(out[k]==-1))
        self.assertEqual({k:p.paid for k,p in paths_by_policy.items()},expected)
        self.assertEqual(paths_by_policy['shared'].shared.clock,12)

    def test_invalid_ticket_rejected_without_partly_opening_a_shadow(self) -> None:
        a = np.ones((2,32),dtype=int)
        a[1,11] = -1
        empty = Query(np.array([],dtype=int),np.empty((0,WIDTH)),False,41)
        for mode in POLICIES:
            pool = Pool(mode)
            with self.assertRaises(ValueError):
                pool.offer(A,empty,a[:0],0)
            with self.assertRaises(ValueError):
                pool.offer(A,question(),a,0)
            self.assertIsNone(pool.unpaid)
            self.assertFalse(pool.pending)
            self.assertEqual((pool.paid,pool.products),(0,0))
            if pool.shared:
                self.assertIsNone(pool.shared.pending)
            self.assertEqual(pool.offer(A,question(),a,11)[2],11)
            pool.settle(True)
            self.assertEqual(pool.paid,1)

    def test_malformed_payments_and_incomplete_offers(self) -> None:
        with self.assertRaises(ValueError):
            Pool('new')
        p = Pool('grow')
        for bad in (-1,32,None,1.5,True):
            with self.assertRaises(ValueError):
                p.offer(A,question(),actions(),bad)
        with self.assertRaises(ValueError):
            p.offer((),question(),actions(),2)
        self.assertEqual(len(p.pending),0)
        p.offer(A,question(),actions(),0)
        with self.assertRaises(RuntimeError):
            p.offer(B,question(),actions(),0)
        for bad in (1,None,[True]):
            with self.assertRaises(ValueError):
                p.settle(bad)
        self.assertEqual(p.paid,0)
        p.settle(True)
        with self.assertRaises(ValueError):
            p.settle(True)
        self.assertEqual(p.paid,1)


if __name__ == '__main__':
    unittest.main()
