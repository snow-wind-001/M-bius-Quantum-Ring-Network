"""Invariants for real-prefix, legal-action coaching and teacher cost accounting."""
import random
import unittest
from unittest.mock import patch

import torch

from experiments import go15_online
from experiments.go16_local_review import preference_rows
from mqr.go import GoBoard
from mqr.go_research import history_output
from mqr.studies import go_coaching as study


class CoachingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_padded_prefix_matches_independent_game_replay(self):
        for layout in ('spatial', 'identity'):
            agent, encoder = go15_online.build(707,layout)
            histories = [[], [1, 2, 12], [43, 44]]
            with torch.no_grad():
                actual = study.prefix_policy(agent, encoder, histories, credit=2)
                for lane, moves in enumerate(histories):
                    board = GoBoard(10)
                    xs = [encoder.encode_board(board)]
                    for action in moves:
                        board.play(action)
                        xs.append(encoder.encode_board(board))
                    expected = history_output(agent, torch.stack(xs)).policy_logits[0]
                    torch.testing.assert_close(actual[lane], expected, atol=2e-5, rtol=2e-5)

    def test_budget_and_selection_precede_feedback(self):
        rows = [dict(ply=i,disagree=i in (3,8)) for i in range(21)]
        selected = study.select_reviews(rows, random.Random(2), active=True)
        plies = {entry['ply'] for entry in selected}
        self.assertEqual(len(plies),4)
        self.assertTrue({3,8} <= plies)
        self.assertEqual(len(study.select_reviews(rows[:4], random.Random(5), active=False)),4)
        with self.assertRaises(ValueError):
            study.select_reviews(rows[:3],random.Random(5),active=True)

    def test_native_teacher_frame_preserves_pass_and_rejects_resign(self):
        frame = ('info move null visits 9 winrate .6 drawrate .0 scorelead -1.3 '
                 'info move pass visits 8 winrate .6 drawrate .0 scorelead -1.3 prior 0.9 '
                 'lcb 0.4 order 0 pv pass C10\nplay pass')
        result = study.parse_analysis(frame,10)
        self.assertEqual(result['root_visits'],9)
        self.assertEqual(result['action'],100)
        self.assertEqual(result['children'][0]['pv'],[100,2])
        scoreless = study.parse_analysis('play pass',10)
        self.assertEqual(scoreless['action'],100)
        self.assertIsNone(scoreless['root_visits'])
        self.assertIsNone(scoreless['score_lead'])
        with self.assertRaises(ValueError):
            study.parse_analysis(frame.replace('play pass','play resign'),10)

    def test_teacher_compares_same_player_and_charges_distinct_branches(self):
        def search(engine,board,budget):
            lead = {():1., (2,):-5., (5,):3.}[tuple(board.move_history)]
            return dict(action=2,score_lead=lead,root_visits=budget+1,children=[],budget=budget,terminal=False)
        with patch.object(study,'engine_search',side_effect=search):
            review = study.coach(None,[5],dict(ply=0,student=5))
            self.assertEqual((review['gain'],review['simulations'],review['calls']),(8.,32,3))
            agree = study.coach(None,[2],dict(ply=0,student=2))
            self.assertEqual((agree['gain'],agree['simulations'],agree['calls']),(0.,24,2))
        with self.assertRaises(ValueError):
            study.coach(None,[5],dict(ply=0,student=2))
        ended = study.replay([100,100]); terminal=study.engine_search(None,ended,8)
        self.assertEqual((terminal['score_lead'],terminal['root_visits']),(-5.5,0))

    def test_loss_reaches_a_legal_move_outside_the_local_pair(self):
        scores = torch.zeros(1,101,requires_grad=True)
        row = dict(legal=[0,2,27,100],root={'children':[{'move':27,'visits':16}]},
                   student=2,teacher=27,local=[0,2],gain=12.)
        loss, info = study.coaching_loss(scores,[row]);loss.backward()
        self.assertEqual(info['qualified'],1)
        self.assertLess(float(scores.grad[0,27]),0.)
        self.assertGreater(float(scores.grad[0,2]),0.)
        self.assertEqual(float(scores.grad[0,1]),0.)
        near_tie = dict(row,gain=.9)
        self.assertEqual(float(study.coaching_loss(scores,[near_tie])[0].detach()),0.)
        self.assertEqual(float(study.coaching_loss(scores,[dict(row,gain=None)])[0].detach()),0.)

    def test_three_way_feedback_preserves_the_action_in_the_game_record(self):
        root = {'children':[{'move':27,'visits':12}]}
        row = {'student':14,'teacher':27,'k1':2,'gain':4.,'local_gain':7.,'root':root}
        targets, changes = preference_rows([row,dict(row,local_gain=None)],True)
        self.assertEqual((changes,targets[0]['student'],targets[0]['gain']),(1,2,7.))
        self.assertEqual((row['student'],targets[1]['student']),(14,14))
        self.assertIs(targets[0]['root'],root)
        control, changes = preference_rows([row],False)
        self.assertEqual(control,[row])
        self.assertEqual(changes,0)


if __name__=='__main__':
    unittest.main()
