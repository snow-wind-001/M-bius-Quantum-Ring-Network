"""Offline semantic-key, ternary-route and one-bit action tests. No network or model required."""

from __future__ import annotations

import json
import unittest
from hashlib import sha256

import numpy as np
import torch

from experiments.lagoon_loop import PLAN
from experiments.lagoon_loop_go import OUT as GAMES, region
from experiments.lagoon_loop_three import OUT as MEASURED, controls, mix, scenes
from experiments.lagoon_loop_trace import OUT as REPLAY
from mqr.go import GoBoard
from mqr.studies.lagoon_loop import TEXTS, TABLE, load
from mqr.studies.lagoon_loop_game import HISTORIES, PERMS, Ring, Student, center, rank_one, route


class TestLagoon(unittest.TestCase):
    def test_frozen_utterance_table(self):
        self.assertEqual(len(TEXTS), 8)
        self.assertTrue(all(len(g) == 10 for g in TEXTS))
        keys = load()
        self.assertEqual(len(keys), 80)
        self.assertEqual(json.loads(TABLE.read_text())['plan'], sha256(PLAN.read_bytes()).hexdigest())
        x = np.stack(list(keys.values()))
        self.assertEqual(x.shape, (80, 1024))
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, atol=1.0e-12, rtol=0)
        for row in scenes():
            self.assertEqual(sorted(row['target']), [0, 1, 2])
            self.assertFalse(set(row['old']) & set(row['new']))
            self.assertTrue(set(row['new']) <= set(keys))

    def test_independent_ternary_interventions(self):
        rows = torch.tensor([[0, 2], [2, 1]])
        gates = controls(rows, 1.0)
        torch.testing.assert_close(gates.sum(-1), torch.ones(2, 3))
        features = torch.arange(30, dtype=torch.float32).reshape(6, 5)
        out = mix(features, gates).reshape(2, 3, 5)
        torch.testing.assert_close(out[:, 0], features.reshape(2, 3, -1).mean(1))
        torch.testing.assert_close(out[:, 1:], features[(rows + torch.tensor([[0], [3]]))])
        zero = controls(rows, 0.0)
        torch.testing.assert_close(zero, gates[:, :1, :].expand_as(zero))

    def test_ring_read_and_intermediate_choice(self):
        ring = Ring()
        with self.assertRaises(RuntimeError):
            ring.read()
        for turn in (2, 1, 1, 0, 2, 0, 1):
            ring.push(turn)
        np.testing.assert_array_equal(ring.read(), [0, 2, 0, 1])
        for perm in PERMS:
            choices = np.stack((np.eye(3)[perm], np.eye(3)))
            for x in HISTORIES:
                key = perm[x[3]]
                self.assertEqual(route(choices, x), (key, x[key]))
                self.assertEqual(route(choices, x, True), (0, x[0]))
        # A nondegenerate centered ternary score cannot be recovered by rank-one projection.
        eye = center(np.eye(3))
        self.assertEqual(np.linalg.matrix_rank(eye), 2)
        self.assertEqual(np.linalg.matrix_rank(rank_one(eye)), 1)

    def test_beliefs_wait_for_paid_verdict(self):
        model = Student()
        prior = model.p.copy()
        with self.assertRaises(ValueError):
            model.settle(True)
        act = model.propose(2)
        np.testing.assert_array_equal(model.p, prior)
        with self.assertRaises(ValueError):
            model.propose(1)
        model.settle(True)
        likelihood = np.where(PERMS[:, 2] == act, 0.6, 0.2)
        np.testing.assert_allclose(model.p, likelihood / likelihood.sum())
        self.assertEqual(model.paid, 1)
        with self.assertRaises(ValueError):
            model.settle(False)

    @unittest.skipUnless(GAMES.exists() and MEASURED.exists(), 'No frozen games')
    def test_legal_games_replay(self):
        trial = json.loads(GAMES.read_text())
        self.assertEqual(trial['source'], sha256(MEASURED.read_bytes()).hexdigest())
        self.assertEqual(trial['topics'], sha256(TABLE.read_bytes()).hexdigest())
        for name, data in trial['runs'].items():
            self.assertEqual(len(data['students']), 32)
            for case in data['students']:
                self.assertEqual(len(case['episodes']), 4)
                self.assertEqual(len(case['curve']), 25)
                model = Student(name != 'frozen')
                for ep in case['episodes']:
                    self.assertEqual(ep['moves'][-2:], [100, 100])
                    board = GoBoard(10)
                    for point in ep['moves'][:8]:
                        board.play(point)
                    for i, r in enumerate(ep['records']):
                        self.assertTrue(all(board.is_legal(p) for p in r['options']))
                        self.assertEqual([region(p) for p in r['options']], [0, 1, 2])
                        a = model.propose(r['guess'])
                        self.assertEqual(a, r['action'])
                        self.assertEqual([region(p) for p in board.move_history[-8::2]], r['x'])
                        self.assertEqual(r['options'][a], ep['moves'][8 + i * 2])
                        board.play(ep['moves'][8 + i * 2])
                        board.play(ep['moves'][9 + i * 2])
                        self.assertEqual(a == r['correct'], r['verdict'])
                        model.settle(r['verdict'])
                    board.play(100)
                    board.play(100)
                    self.assertTrue(board.game_over)
                self.assertEqual(model.paid, 24)
                np.testing.assert_allclose(model.p, r['posterior'])

    @unittest.skipUnless(REPLAY.exists(), 'No replay record')
    def test_selected_response_replay(self):
        data = json.loads(REPLAY.read_text())
        self.assertEqual(data['source'], sha256(GAMES.read_bytes()).hexdigest())
        self.assertEqual(len(data['log']), 24)
        self.assertLess(data['max_error'], 0.002)
        self.assertEqual(data['cost']['pulses'], 96)


if __name__ == '__main__':
    unittest.main()
