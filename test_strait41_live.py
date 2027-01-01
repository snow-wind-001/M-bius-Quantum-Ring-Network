"""Offline personal E41B classroom tests, with synthetic cues and replies only."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.strait41_live import ROOT, Room, env, model_id, packed, parse


def quiet(_):
    pass


def one(_):
    return '1'


class ClassroomTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='strait41-unittest-')
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'test.json'

    def fresh(self, **kwargs):
        room = Room(self.path, new=True, **kwargs)
        self.assertTrue(room.resume())
        return room

    def test_explicit_axis_only_and_no_oracle(self):
        calls = []

        def encoder(cue):
            calls.append(cue)
            return np.array([[1, 3, 2], [0, 1, 4]])

        with patch.object(env, 'curriculum', side_effect=AssertionError), \
             patch.object(env.lang, 'load', side_effect=AssertionError), \
             patch.object(env, 'SayuriGTPClient', side_effect=AssertionError):
            room = self.fresh()
            for axis, clause in enumerate(('只看斜对角', '四手之前')):
                scores = parse(axis, clause, encoder)
                self.assertTrue(room.start(axis, '重名', scores, one, quiet))
        self.assertEqual(calls, ['只看斜对角', '四手之前'])
        self.assertEqual([e['explicit'] for e in room.events], [2, 1])
        self.assertEqual(set(room.student.shared), {'时间·重名', '区域·重名'})
        self.assertTrue(all(cue not in self.path.read_text() for cue in calls))
        with self.assertRaises(ValueError):
            parse(0, ' ', encoder)
        with self.assertRaises(ValueError):
            parse(0, '另一个', lambda _: np.full((2, 3), np.nan))
        with self.assertRaises(ValueError):
            room.start(0, '不可\n显示', [1, 2, 3], one, quiet)

    def test_preanswer_commit_and_pause_resume(self):
        room = self.fresh()
        screens = []
        responses = iter(['1', 'q'])

        def ask(_):
            pending = json.loads(self.path.read_bytes())['data']['events'][0]['rows'][-1]
            self.assertIsNone(pending['bit'])
            self.assertIsNone(pending['step'])
            self.assertIn(pending['decision']['action'], (0, 1))
            self.assertEqual(len(room.student.cards), (len(screens)-1)//2)
            return next(responses)

        self.assertFalse(room.start(0, '青', [3, 1, 0], ask, screens.append))
        raw = self.path.read_bytes()
        inspect = Room(self.path)
        self.assertFalse(inspect.resume(lambda _: self.fail('unexpected'), quiet, readonly=True))
        self.assertEqual(raw, self.path.read_bytes())
        self.assertIn('教学 1 位', inspect.report())
        r = Room(self.path)
        again = []
        self.assertTrue(r.resume(one, again.append))
        self.assertEqual(again[0], screens[-1])
        self.assertEqual(r.games, 2)
        self.assertEqual(len(r.events[0]['rows']), 16)
        self.assertTrue(all(g[-2:] == [100, 100] for g in r.events[0]['end']['games']))
        other = Room(self.path.with_name('other'), new=True)
        other.resume()
        other.start(0, '青', [3, 1, 0], one, quiet)
        self.assertEqual(r.data, other.data)

    def test_reuse_constraints_and_review_without_update(self):
        room = self.fresh(policy='five')
        self.assertTrue(room.start(1, '甲', [3, 2, 1], one, quiet))
        previous = room.student.shared['区域·甲'].copy()
        gate = room.student.read(0)
        self.assertGreater(gate[-1], 0.)
        self.assertGreater(np.linalg.norm(previous - 1./3.), .001)
        count = 0

        def second(_):
            nonlocal count
            if count == 0:
                np.testing.assert_array_equal(room.student.p, previous)
            count += 1
            return '2'

        self.assertTrue(room.start(1, '甲', [2, 3, 1], second, quiet))
        self.assertEqual(count, 5)
        self.assertGreaterEqual(gate[3:6] @ room.student.shared['区域·甲'], gate[-1] - 1.e-9)
        before = model_id(room.student)
        self.assertFalse(room.review(1, lambda _: 'q', quiet))
        r = Room(self.path)
        self.assertTrue(r.resume(one, quiet))
        self.assertEqual(before, model_id(r.student))
        self.assertEqual(r.games, 5)
        self.assertIn('教学 10 位，回访 8 位', r.report())
        self.assertTrue(all(row['step'] is None for row in r.events[-1]['rows']))
        self.assertEqual(r.events[-1]['scores'], r.events[0]['scores'])
        with self.assertRaises(ValueError):
            r.review(3, one, quiet)

    def test_all_skipped_is_not_a_lesson(self):
        room = self.fresh(policy='solo')
        room.start(1, '甲', [1, 2, 3], one, quiet)
        before = model_id(room.student)
        self.assertTrue(room.start(1, '甲', [3, 2, 1], lambda _: 's', quiet))
        self.assertEqual(model_id(room.student), before)
        self.assertEqual(len(room.lessons), 1)
        self.assertEqual(room.games, 4)
        reopened = Room(self.path)
        self.assertTrue(reopened.resume(readonly=True))
        self.assertEqual(reopened.report(), room.report())

    def test_external_private_log_and_stale_writer(self):
        with self.assertRaises(ValueError):
            Room(ROOT/'forbidden-strait-private.json', new=True)
        room = self.fresh()
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(ValueError):
            Room(self.path, new=True)
        other = Room(self.path)
        other.resume()
        room.start(0, '一', [1, 2, 3], one, quiet)
        raw = self.path.read_bytes()
        with self.assertRaises(ValueError):
            other.start(0, '甲', [3, 2, 1], one, quiet)
        self.assertEqual(raw, self.path.read_bytes())
        link = self.path.with_name('link')
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            Room(link)
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            Room(self.path)

    def test_replay_rejects_altered_decisions_and_terminal_game(self):
        room = self.fresh()
        room.start(0, '一', [1, 2, 3], one, quiet)
        raw = self.path.read_bytes()
        for field in ('action', 'move', 'step', 'model'):
            wrapper = json.loads(raw)
            c = wrapper['data']['events'][0]
            if field == 'action':
                c['rows'][0]['decision']['action'] ^= 1
            if field == 'move':
                c['end']['games'][0].pop()
            if field == 'step':
                c['rows'][0]['step'][0] = 1000.
            if field == 'model':
                c['end']['model'] = 'wrong'
            wrapper['sha256'] = sha256(packed(wrapper['data'])).hexdigest()
            self.path.write_bytes(packed(wrapper))
            with self.assertRaises(ValueError):
                Room(self.path).resume(readonly=True)


if __name__ == '__main__':
    unittest.main()
