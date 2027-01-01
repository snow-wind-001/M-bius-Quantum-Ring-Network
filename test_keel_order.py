"""Offline E16 order and adaptive proof tests."""
from itertools import product
import unittest

import numpy as np

from experiments.keel_order import draw, final_board
from mqr.go import GoBoard
from mqr.studies.keel_order import (MAPS, PROFILES, Q, WRITES, CandidateBank, Readout,
                                    concepts, events, terminal)
from mqr.studies.keel_phase import CLASS, TRACE, Revision, unique


class OrderTests(unittest.TestCase):
    def test_orthogonal_cores(self):
        for matrices in Q.values():
            for q in matrices:
                np.testing.assert_allclose(q.T@q,np.eye(5),rtol=0,atol=2.e-15)
                self.assertAlmostEqual(float(np.linalg.det(q)),1.,places=14)
        a,b = Q['givens'][:2]
        self.assertGreater(np.linalg.norm(a@b-b@a),1.)
        for a,b in product(Q['commute'],repeat=2):
            np.testing.assert_array_equal(a@b,b@a)

    def test_exact_collision_and_affine_writes(self):
        x = np.array([[0,0,0,1,0],[0,0,1,0,0]])
        out = terminal(x,'commute')
        np.testing.assert_array_equal(out[0],out[1])
        z = terminal(x,'givens')
        np.testing.assert_array_equal(z,np.eye(5)[[2,0]])
        self.assertFalse(np.array_equal(*terminal(x,'commute_write')))
        for name in ('commute','givens'):
            h = np.eye(5)[0]
            for symbol in x[0]:
                h = Q[name][symbol]@h+WRITES[symbol]
            np.testing.assert_array_equal(h,terminal(x,name+'_write')[0])

    def test_exhaustive_lift(self):
        x = np.array(list(product(range(4),repeat=6)))
        np.testing.assert_array_equal(terminal(x,'givens'),terminal(x,'discrete'))
        for p in range(4):
            for j in range(4):
                out = Q['givens'][j] @ np.eye(5)[p]
                loc = (j+1)%4 if p==j else j if p==(j+1)%4 else p
                np.testing.assert_array_equal(out,np.eye(5)[loc])

    def test_real_histories(self):
        rng = np.random.default_rng(37)
        for n in (5,7,12,16):
            short,long = draw(rng,n,set())
            np.testing.assert_array_equal(short.x,long.x)
            np.testing.assert_array_equal(short.x[::2,-3],short.x[1::2,-2])
            np.testing.assert_array_equal(short.x[::2,-2],short.x[1::2,-3])
            np.testing.assert_array_equal(short.x[::2,:-3],short.x[1::2,:-3])
            self.assertTrue(np.all(short.x[::2,-2]!=short.x[1::2,-2]))
            for p in (short,long):
                root = final_board(p.arena.moves)
                for row in p.arena.moves.tolist():
                    b = GoBoard(10)
                    for spot in row:
                        self.assertEqual(b.play(spot).captures,0)
                    self.assertEqual(b.position_key(),root.position_key())
                expected = PROFILES[:,p.teacher_state].transpose(1,2,0)
                for code in ('discrete','givens'):
                    np.testing.assert_array_equal(concepts(p.x,code),expected)
                a = np.ones(16,int)
                self.assertFalse(p.settle(a,4,-a))
                self.assertTrue(p.settle(a,4,a))
                self.assertIsNone(p.settle(a,None,-a))

    def test_invalid_events(self):
        for x in [np.ones((2,5),int),np.ones((1,8),int)*4,np.array([[10,1,90,4],[4,1,5,2]])]:
            with self.assertRaises(ValueError):
                events(x)

    def test_readout_matches_closed_form(self):
        rng = np.random.default_rng(243)
        x = rng.normal(size=(8,5))
        y = rng.choice([-1,1],len(x))
        model = Readout()
        for j in range(len(y)):
            a = model.offer(x,j)
            with self.assertRaises(ValueError):
                model.offer(x,j)
            model.settle(bool(y[j]==a[j]))
            z = np.column_stack((x[:j+1],np.ones(j+1)))
            ref = np.linalg.solve(np.eye(6)+z.T@z,z.T@y[:j+1])
            np.testing.assert_allclose(model.w,ref,atol=1.e-13)
            with self.assertRaises(ValueError):
                model.settle(True)

    def test_classes_on_all_two_symbol_words(self):
        self.assertEqual(TRACE,[2,20,72,72])
        np.testing.assert_array_equal(np.unique(CLASS,return_counts=True)[1],np.full(72,2))
        x = np.array(list(product(range(4),repeat=2)))
        z = concepts(x,'discrete')
        for j in range(72):
            cols = z[:,CLASS==j]
            np.testing.assert_array_equal(cols[:,0],cols[:,1])
        for j,m in enumerate(MAPS):
            rev = int(np.flatnonzero((MAPS==(3-m)).all(1))[0])
            np.testing.assert_array_equal(np.sort(CLASS[j]),np.sort(CLASS[rev]))

    def test_seal_and_isolation(self):
        x = np.array(list(product(range(4),repeat=2)))
        z = concepts(x,'discrete')
        agent = CandidateBank(True)
        for name in range(2):
            agent.begin(name)
            for _ in range(16):
                a,i = agent.offer(z)
                if i is None:
                    break
                agent.settle(bool(a[i]==z[i,2,name]))
            agent.seal()
            np.testing.assert_array_equal(agent.predict(0,z),z[:,2,0])
        with self.assertRaises(ValueError):
            agent.begin(0)

    def test_switch_proof_and_freeze(self):
        words = np.array(list(product(range(4),repeat=3)))
        z = concepts(words,'discrete')
        agent = Revision('safe')
        for j in (0,1,0):
            agent.begin()
            for _ in range(16):
                a,i = agent.offer(z)
                if i is None:
                    break
                with self.assertRaises(ValueError):
                    agent.seal()
                agent.settle(bool(a[i]==z[i,j,2]))
            agent.seal()
            self.assertTrue(unique(agent.full))
            self.assertTrue(agent.archive[-1][j,2])
            self.assertTrue(agent.archive[0][0,2])
            self.assertFalse(agent.archive[0].flags.writeable)
        self.assertTrue(agent.reset)


if __name__=='__main__':
    unittest.main()
