"""Offline E42B personal classroom checks with simulated decisions and local journals."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import crossing42_live as live


class LocalMenu:
    """A teacher-free 16 x 3 predictor fixture. Record only its public input."""
    def __init__(self):
        self.fingerprints = {'4101': 'a'*64, '4102': 'b'*64}
        self.calls = []

    def menu(self, history, axis, explicit, pts):
        self.calls.append((history.copy(), axis, explicit, pts.copy()))
        t = np.arange(16)/30.
        return np.stack((t, t*.5, -.02*t), axis=1)


def quiet(_):
    pass


def two(_):
    return '2'


class InteractiveChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='crossing42-unit-')
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'class.json'
        self.menu = LocalMenu()
        for guard in (
            patch.object(live, '_predictor', return_value=self.menu),
            patch.object(live.env, 'curriculum', side_effect=AssertionError),
            patch.object(live.env.lang, 'load', side_effect=AssertionError),
            patch.object(live.env, 'SayuriGTPClient', side_effect=AssertionError),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    def fresh(self, policy='bank'):
        room = live.Room(self.path, new=True, policy=policy)
        self.assertTrue(room.resume())
        return room

    def test_no_name_or_side_in_encoder_and_preanswer_commit(self):
        room = self.fresh()
        calls = []

        def encoder(cue):
            calls.append(cue)
            return np.array([[1., 2., 3.], [1., 0., 2.]])

        def reply(prompt):
            self.assertNotIn('黑', prompt)
            self.assertNotIn('白', prompt)
            record = json.loads(self.path.read_bytes())['data']['events'][0]
            self.assertNotIn('side', record)
            self.assertNotIn('target', record)
            row = record['rows'][-1]
            self.assertIsNone(row['step'])
            self.assertIsNone(row['bit'])
            choice = row['decision']
            history, axis, explicit, pts = self.menu.calls[-1]
            self.assertEqual((axis, explicit), (0, 2))
            self.assertTrue(set(choice['pair']) <= set(pts))
            self.assertEqual(len(history), live.env.TIMES[choice['turn']])
            return '2'

        scores = live.parse(0, '只比较斜向邻居的均值', encoder)
        self.assertTrue(room.start(0, '青', scores, reply, quiet))
        self.assertEqual(calls, ['只比较斜向邻居的均值'])
        self.assertNotIn(calls[0], self.path.read_text())
        self.assertEqual(len(self.menu.calls), 16)
        event = room.events[0]
        for row in event['rows']:
            d = row['decision']
            played = event['end']['games'][d['game']][live.env.TIMES[d['turn']]]
            self.assertEqual(played, d['pair'][d['action']])
        self.assertTrue(all(m[-2:] == [100, 100] for m in event['end']['games']))

    def test_new_side_carries_name_only_and_protects_review(self):
        room = self.fresh('five')
        room.start(1, '甲', [2, 1, 0], two, quiet)
        prior = room.student.shared['区域·甲'].copy()
        packet = room.student.read(0)
        self.assertGreater(packet[9], 0.)
        self.assertGreater(np.linalg.norm(prior-1./3), .01)
        self.assertGreater(room.student.recall(0).sum(), 0.)

        def opposite(_):
            if not room.student.cards:
                np.testing.assert_array_equal(room.student.p, np.zeros(3))
                np.testing.assert_array_equal(room.student.post[:3], prior/2.)
                np.testing.assert_array_equal(room.student.post[3:], prior/2.)
            return '1'

        self.assertTrue(room.start(1, '甲', [1, 2, 0], opposite, quiet))
        self.assertLess(room.student.recall(1).sum(), 0.)
        self.assertGreaterEqual(room.student.recall(0) @ packet[6:9], .75*packet[9]-1.e-9)
        before = live.model_id(room.student)
        self.assertTrue(room.review(1, two, quiet))
        self.assertEqual(before, live.model_id(room.student))
        self.assertIn('教学 10 位，回访 8 位', room.report())
        self.assertTrue(all(r['step'] is None and not r['decision']['buy']
                            for r in room.events[-1]['rows']))
        self.assertEqual(room.games, 5)

    def test_pause_and_resume_same_decision_readonly_is_inert(self):
        room = self.fresh('five')
        screens = []
        replies = iter(('1', 'q'))
        self.assertFalse(room.start(0, '景', [1, 0, 3], lambda _: next(replies), screens.append))
        data = self.path.read_bytes()
        paused = live.Room(self.path)
        self.assertFalse(paused.resume(lambda _: self.fail('unexpected'), quiet, readonly=True))
        self.assertEqual(self.path.read_bytes(), data)
        self.assertIn('教学 1 位', paused.report())
        again = live.Room(self.path)
        resumed = []
        self.assertTrue(again.resume(two, resumed.append))
        self.assertEqual(resumed[0], screens[-1])
        self.assertEqual(len(again.lessons), 1)
        self.assertFalse(again.review(1, lambda _: 'q', quiet))
        end = live.Room(self.path)
        self.assertTrue(end.resume(two, quiet))
        self.assertEqual(end.games, 3)
        self.assertEqual(live.model_id(end.student), live.model_id(again.student))

    def test_compact_retrieves_from_two_blocks_across_pauses(self):
        room = live.Room(self.path,new=True,policy='five',compact=True)
        room.resume()
        for j in range(7):
            self.assertTrue(room.start(0,'青',[2.,0.,1.],two,quiet))
        self.assertTrue(room.review(1,two,quiet))
        self.assertNotIn('shared',vars(room.student))
        self.assertEqual(room.student.memory(),768)
        self.assertEqual(room.student.latest,{'时间·青':6})
        self.assertFalse(room.start(1,'新',[0.,0.,1.],lambda _:'q',quiet))
        self.assertIn('区域·新',room.report())
        again = live.Room(self.path)
        self.assertFalse(again.resume(readonly=True))
        self.assertEqual(again.report(),room.report())
        self.assertIsInstance(again.student,live.CompactProfile)

    def test_existing_profile_cannot_switch_storage(self):
        self.fresh()
        with self.assertRaises(ValueError):
            live.Room(self.path,compact=True)

    def test_skipping_all_rolls_back_even_for_solo(self):
        room = self.fresh('solo')
        room.start(0, '甲', [0, 0, 1], two, quiet)
        prior = live.model_id(room.student)
        self.assertTrue(room.start(0, '甲', [1, 0, 0], lambda _: 's', quiet))
        self.assertTrue(room.start(1, '乙', [1, 0, 0], lambda _: 's', quiet))
        self.assertEqual(live.model_id(room.student), prior)
        self.assertEqual(len(room.lessons), 1)
        self.assertEqual(room.games, 6)
        reloaded = live.Room(self.path)
        self.assertTrue(reloaded.resume(readonly=True))
        self.assertEqual(reloaded.report(), room.report())

    def test_bound_weights_private_storage_and_no_legacy_import(self):
        with self.assertRaises(ValueError):
            live.Room(live.ROOT/'crossing42-private.json', new=True)
        room = self.fresh()
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(room.data['weights']['rank'], self.menu.fingerprints)
        with self.assertRaises(ValueError):
            live.previous.Room(self.path)
        with self.assertRaises(ValueError):
            live.Room(self.path, new=True)
        other = live.Room(self.path)
        other.resume()
        room.start(0, '甲', [0, 0, 1], two, quiet)
        with self.assertRaises(ValueError):
            other.start(1, '乙', [0, 0, 1], two, quiet)
        self.menu.fingerprints['4102'] = 'f'*64
        with self.assertRaises(ValueError):
            live.Room(self.path)

    def test_rejects_edits_even_with_recalculated_checksum(self):
        room = self.fresh()
        room.start(0, '甲', [1, 0, 0], two, quiet)
        raw = self.path.read_bytes()
        for what in ('bit', 'action', 'step', 'moves', 'model', 'fingerprints'):
            wrapper = json.loads(raw)
            c = wrapper['data']['events'][0]
            first = c['rows'][0]
            if what == 'bit':
                first['bit'] ^= 1
            elif what == 'action':
                first['decision']['action'] ^= 1
            elif what == 'step':
                first['step'][0] += .1
            elif what == 'moves':
                c['end']['games'][0].pop()
            elif what == 'model':
                c['end']['model'] = ''
            else:
                wrapper['data']['weights']['rank']['4102'] = 'c'*64
            wrapper['sha256'] = sha256(live.packed(wrapper['data'])).hexdigest()
            self.path.write_bytes(live.packed(wrapper))
            with self.assertRaises(ValueError):
                live.Room(self.path).resume(readonly=True)


if __name__ == '__main__':
    unittest.main()
