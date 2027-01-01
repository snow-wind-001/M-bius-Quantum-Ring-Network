"""Offline E14 audit checks on synthetic windows and sealed teacher information."""
from __future__ import annotations

from itertools import combinations
import unittest

import numpy as np

from analysis.buoy_audit import labels, sampling, semantic_target, replay
from experiments import buoy_online as base
from experiments.buoy_text import instruction
from mqr.studies.buoy_query import Query, Reader, WIDTH


class BuoyAuditTests(unittest.TestCase):
    def test_independent_question_gold(self) -> None:
        for group in ((0,1,4,5), (1,6,7,9)):
            options = list(combinations(group, 3))
            for pair in combinations(options, 2):
                for family in 'ABNUHZR':
                    for cell in range(4):
                        text, answer = instruction(pair, family, cell)
                        self.assertEqual(semantic_target(text), pair[answer])

    def test_recover_teacher_from_board_only(self) -> None:
        arena = base.draw(24777, 12)
        for i,j,k in combinations(range(10),3):
            for flag in (True,False):
                rule = i,j,k,flag,1
                np.testing.assert_array_equal(labels(arena.moves,rule),base.truth(arena.truth,rule))

    def test_unequal_spacing_and_uniform_ties(self) -> None:
        actions = np.ones((2,32),int)
        y = np.ones(32,int)
        y[:2] = -1
        all_equal = sampling(actions,y,0)
        self.assertEqual(all_equal['variation'],0.)
        self.assertEqual(all_equal['scan']['informative'],0.)
        actions[1,:16] *= -1
        out = sampling(actions,y,0)
        self.assertEqual(out['scan']['misleading'],18/32)
        self.assertEqual(out['uniform']['misleading'],2/16)

    def test_unpaid_rows_target_and_text_do_not_affect_paid_step(self) -> None:
        q = Query(np.arange(4),np.eye(4,WIDTH),False,0)
        actions = np.ones((4,32),int)
        actions[1:] *= -1
        arena = base.draw(24211, 14)
        follow = np.ones((32,2),int)
        ya = np.ones(32,int)
        yb = -ya.copy()
        yb[4] = 1
        a = q,actions,4,arena,follow,ya,0,'first'
        b = q,actions,4,arena,follow,yb,3,'unobserved'
        first, second = Reader(), Reader()
        record_a = base.transact(first,a)
        record_b = base.transact(second,b)
        self.assertNotEqual(record_a['hits'],record_b['hits'])
        for key in ('choice','row','seen','action','second','correct','step','anchors'):
            self.assertEqual(record_a[key],record_b[key])
        for name in ('w','memory','anchors','values'):
            np.testing.assert_array_equal(getattr(first,name),getattr(second,name))
        replay(Reader(),a,record_a)
        with self.assertRaises(ArithmeticError):
            replay(Reader(),a,record_a | {'correct':False})

    def test_paid_feedback_requires_finished_window_and_exactly_once(self) -> None:
        game = base.draw(14667, 14)
        action = np.ones(32,int)
        mask = np.arange(32)==6
        with self.assertRaises(RuntimeError):
            game.feedback(action,mask)
        game.play(action)
        game.reply()
        with self.assertRaises(RuntimeError):
            game.feedback(action,mask)
        game.finish(action)
        self.assertEqual(game.complete,32)
        self.assertEqual(game.feedback(action,mask),[True])
        with self.assertRaises(RuntimeError):
            game.feedback(action,mask)


if __name__=='__main__':
    unittest.main()
