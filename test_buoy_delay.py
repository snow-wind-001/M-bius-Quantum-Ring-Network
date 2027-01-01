"""Offline checks of legal histories, stream causality, paired identifiability and the segment DP."""
from __future__ import annotations

from collections import Counter
from itertools import combinations, product
import unittest

import numpy as np

from experiments.buoy_delay_arena import draw, teacher
from experiments.buoy_delay_jitter import perturb
from mqr.go import GoBoard
from mqr.studies.buoy_delay import BlockFilter, Switch, signatures
from mqr.studies.buoy_delay_jitter import decode, select


class DelayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = draw(33114)
        cls.gate = BlockFilter(cls.reference.short[0].reshape(-1,4))
        cls.p = draw(33115)

    def test_legal_permutations_and_balanced_first_events(self):
        p = self.p
        for i in range(2):
            x = p.labels[i]
            self.assertEqual(len(np.unique(x[:,:,0],axis=0)),32)
            self.assertTrue(np.array_equal(x,teacher(p.suffix[i][:,:20])))
        for moves in (p.mixed,p.clear,*p.suffix,perturb(p,87415)):
            for row in moves:
                b = GoBoard(10)
                for q in row.tolist():
                    self.assertEqual(b.play(q).captures,0)
                self.assertEqual(b.position_key(),p.root.position_key())

    def test_geometry_gate_reads_only_placements(self):
        p = self.p
        self.assertTrue(self.gate.keep.all())
        self.assertFalse(self.gate.value.any())
        first, last, n = self.gate.select(p.mixed)
        self.assertTrue((n==6).all())
        self.assertTrue(np.array_equal(first,p.short[0]))
        self.assertTrue(np.array_equal(last,p.short[1]))
        first, last, n = self.gate.select(p.clear)
        self.assertTrue((n==5).all())
        self.assertTrue(np.array_equal(first,p.short[0]))
        self.assertTrue(np.array_equal(first,last))
        with self.assertRaises(ValueError):
            self.gate.select(p.mixed[:,:19])
        with self.assertRaises(ValueError):
            self.gate.select(p.mixed[:,:16])
        with self.assertRaises(ValueError):
            signatures(np.array([0,1,2,100]))
        with self.assertRaises(ValueError):
            signatures(np.ones(4))

    def test_causal_selection_after_two_actions_and_passes(self):
        policy = Switch('active')
        options = np.ones((2,32),dtype=int)
        options[1,7:] = -1
        a, ids = policy.offer(options,2)
        self.assertEqual(np.flatnonzero(ids).tolist(),[7])
        self.assertTrue((a==1).all())
        with self.assertRaises(ValueError):
            policy.offer(options,0)
        with self.assertRaises(ValueError):
            policy.settle([])
        game = self.p.game()
        with self.assertRaises(RuntimeError):
            game.feedback(options[1],ids)
        game.play(a)
        game.reply()
        game.finish(-a)
        self.assertEqual(game.complete,32)
        policy.settle(game.feedback(options[1],ids))
        self.assertTrue((a==1).all())
        self.assertEqual(policy.choice,1)
        self.assertTrue(np.array_equal(policy.offer(options,9)[0],options[1]))
        with self.assertRaises(RuntimeError):
            game.feedback(options[1],ids)

    def test_no_information_on_equal_actions(self):
        for name in ('random','active','first','sparse'):
            policy = Switch(name)
            _, buy = policy.offer(np.ones((2,32),dtype=int),2)
            self.assertEqual(int(buy.sum()),int(name=='random'))
            policy.settle([False]*int(buy.sum()))
            self.assertEqual(policy.choice,0)

    def test_same_input_upper_bound(self):
        target = np.stack([x[:,0,0] for x in self.p.labels])
        upper = 1-.5*np.mean(target[0]!=target[1])
        self.assertAlmostEqual(upper,.75)
        rng = np.random.default_rng(123)
        for _ in range(40):
            self.assertLessEqual(np.mean(rng.choice([-1,1],32)==target),upper)
        self.assertEqual(np.mean(target[0]==target),upper)

    def test_marginal_dp_against_exhaustive_paths(self):
        for number in (1,2,3):
            for bits in product((False,True),repeat=7):
                mask = np.array([bits])
                paths = [q for q in combinations(np.flatnonzero(mask),number)
                         if all(j-i >= 2 for i,j in zip(q,q[1:]))]
                if not paths:
                    with self.assertRaises(ValueError):
                        decode(mask,number)
                    continue
                count, greedy, marginal = decode(mask,number)
                weights = [Counter(c) for c in zip(*paths)]
                score = lambda q: sum(w[v] for w,v in zip(weights,q))
                self.assertEqual(count[0],len(paths))
                self.assertEqual(tuple(greedy[0]),paths[0])
                self.assertEqual(tuple(marginal[0]),max(paths,key=score))

    def test_action_vote_against_eager_archived_table_evaluation(self):
        from mqr.studies.buoy_delay_vote import vote
        from mqr.studies.harbor_rule import rotation, TRI
        rng = np.random.default_rng(8812)
        mask = np.ones((2,12),dtype=bool)
        mask[1,3:5] = False
        signs = rng.choice([-1,1],size=(*mask.shape,4))
        for code in (1,-2,3,-4,5,-6,7,-len(TRI)*7):
            for bias in (-.1, .3):
                action,counts = vote(mask,signs,code,bias)
                for i in range(len(mask)):
                    paths = [q for q in combinations(np.flatnonzero(mask[i]),5)
                             if all(b-a>=2 for a,b in zip(q,q[1:]))]
                    votes = rotation(signs[i,np.asarray(paths)],code)
                    self.assertEqual(counts[i].sum(),len(paths))
                    self.assertEqual(action[i],1 if votes.sum()+bias >= 0 else -1)

    def test_half_block_stagger_without_phase_marker(self):
        p = self.p
        x = perturb(p,28118)
        labels = p.labels[0]
        self.assertEqual(x.shape,(32,56))
        self.assertTrue(np.array_equal(x,perturb(p,28118)))
        count, early, best = select(self.gate,x)
        self.assertTrue((count>=1).all())
        self.assertTrue((count>1).any())
        for selected in (early,best):
            self.assertEqual(selected.shape,(32,20))
            self.assertFalse(signatures(selected.reshape(-1,4)).any())
            self.assertTrue(np.array_equal(teacher(selected)[count==1],labels[count==1]))


if __name__ == '__main__':
    unittest.main()
