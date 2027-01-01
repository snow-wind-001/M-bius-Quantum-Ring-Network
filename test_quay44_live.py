"""Local E44 replay tests. No checkpoint, teacher, user file or model download."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import quay44_live as live
from mqr.studies.tide43_mixture import Recall
from mqr.studies.crossing42_student import probability


class Menu:
    """Independent three-component menu containing no user preferences."""

    def __init__(self):
        self.fingerprints = {'4101': 'a'*64, '4102': 'b'*64}
        self.calls = []

    def menu(self, history, axis, explicit, pts):
        x = np.random.default_rng(sum(pts)+100*len(history)).uniform(-.6, .6, size=(16, 3))
        self.calls.append((history.copy(), axis, explicit, pts.copy(), x))
        return x


def quiet(_):
    pass


def two(_):
    return '2'


class InteractiveChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='quay44-unit-')
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'class.json'
        self.menu = Menu()
        for guard in (
            patch.object(live, '_predictor', return_value=self.menu),
            patch.object(live.env, 'curriculum', side_effect=AssertionError),
            patch.object(live.env.lang, 'load', side_effect=AssertionError),
            patch.object(live.env, 'SayuriGTPClient', side_effect=AssertionError),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.room = live.Room(self.path, new=True)
        self.assertTrue(self.room.resume())

    def coach(self, meaning, side):
        def reply(_):
            ev = json.loads(self.path.read_bytes())['data']['events'][-1]
            self.assertFalse({'meaning', 'side', 'target', 'orientation'} & ev.keys())
            row = ev['rows'][-1]
            self.assertIsNone(row['bit'])
            self.assertIsNone(row['step'])
            d = row['decision']
            h, _, _, pts, x = self.menu.calls[-1]
            self.assertEqual(len(h), live.env.TIMES[d['turn']])
            a, b = (pts.index(p) for p in d['pair'])
            self.assertEqual(d['credit'], self.room.student.credit.tolist())
            self.assertEqual(d['before'], live.model_id(self.room.student))
            return '2' if side*(x[b, meaning]-x[a, meaning]) > 0 else '1'
        return reply

    def test_public_clause_only_and_committed_moves(self):
        calls = []

        def encoder(cue):
            calls.append(cue)
            return np.array([[0., 0., 1.], [1., 0., 0.]])

        scores = live.parse(0, '只考虑候选点本身', encoder)
        self.assertTrue(self.room.start(0, '蓝', scores, self.coach(1, -1), quiet))
        self.assertEqual(calls, ['只考虑候选点本身'])
        self.assertNotIn(calls[0], self.path.read_text())
        self.assertTrue(all(c[1:3] == (0, 0) for c in self.menu.calls))
        event = self.room.events[0]
        self.assertEqual(len(event['rows']), 16)
        for row in event['rows']:
            d = row['decision']
            game = event['end']['games'][d['game']]
            self.assertEqual(game[live.env.TIMES[d['turn']]], d['pair'][d['action']])
            self.assertEqual(game[-2:], [100, 100])

    def test_switch_recovery_sharing_and_review(self):
        s = self.room.student
        for j, (hidden, side) in enumerate(((0, 1), (2, -1), (0, 1))):
            old = s.credit.copy()
            sources = Recall.options(s, '时间·蓝')
            trail = []

            def reply(prompt):
                if not trail:
                    prior = .85*old+.15/3
                    np.testing.assert_allclose(s.credit, prior, atol=1.e-12)
                    np.testing.assert_allclose(s.post[:3], prior @ sources / 2., atol=1.e-12)
                    np.testing.assert_array_equal(s.p, np.zeros(3))
                trail.append(1)
                return self.coach(hidden, side)(prompt)

            self.assertTrue(self.room.start(0, '蓝', [2, 1, 0], reply, quiet))
            self.assertTrue(2 <= len(trail) <= 4)
            self.assertTrue(all(row['decision']['credit'] == self.room.events[-1]['rows'][0]['decision']['credit']
                                for row in self.room.events[-1]['rows']))
            post = s.read(j)[:6].reshape(2, 3)
            self.assertEqual(post.sum(0).argmax(), hidden)
            self.assertEqual(post.sum(1).argmax(), int(side < 0))
            change = self.room.events[-1]['mixture']['switch']
            if j:
                self.assertEqual(change, dict(previous=j, meaning=True, orientation=True))
            for k in range(j+1):
                record = s.read(k)
                np.testing.assert_allclose(s.recall(k), record[:3]-record[3:6], atol=1.e-12)
        self.assertGreater(np.linalg.norm(s.credit-1/3.), .01)
        before = live.model_id(s)
        self.assertTrue(self.room.review(1, two, quiet))
        self.assertEqual(before, live.model_id(s))
        self.assertTrue(all(r['step'] is None and not r['decision']['buy']
                            for r in self.room.events[-1]['rows']))
        self.assertIn('推测含义变化', self.room.report())
        self.assertEqual(self.room.games, 7)

    def test_second_choice_changes_only_on_second_received_answer(self):
        replies = iter(['s', '1', 's', '2', '1', '2'])
        self.assertTrue(self.room.start(0, '白露', [1, 0, 2], lambda _: next(replies), quiet))
        rows = self.room.events[0]['rows']
        self.assertEqual([r['decision']['paid_before'] for r in rows[:5]], [0, 0, 1, 1, 2])
        for j, row in enumerate(rows):
            d = row['decision']
            if j not in (2, 3):
                self.assertIsNone(d['alternative'])
                continue
            post = np.array(rows[1]['step'][3])
            _, _, _, pts, x = self.menu.calls[j]
            gaps = x[live.R]-x[live.L]
            joint = live.gain(gaps, post)
            best = int(joint.round(10).argmax())
            self.assertEqual(d['alternative'], [pts[live.L[best]], pts[live.R[best]]])
            rated = []
            for gain, gap in zip(joint, gaps, strict=True):
                v = probability(gap)
                yes = (post*v).reshape(2, 3).sum(axis=0)
                no = (post*(1-v)).reshape(2, 3).sum(axis=0)
                rated.append(yes.max()+no.max()-post.reshape(2, 3).sum(axis=0).max()+.10*gain)
            k = int(np.array(rated).round(10).argmax())
            self.assertEqual(d['pair'], [pts[live.L[k]], pts[live.R[k]]])
        self.assertIsNone(rows[2]['step'])
        self.assertEqual(sum(r['step'] is not None for r in rows), sum(r['bit'] >= 0 for r in rows))
        self.assertIn('第二次有效提问', self.room.report())

    def test_last_single_answer_does_not_invent_a_second(self):
        responses = iter(['s']*15+['2'])
        self.assertTrue(self.room.start(1, '青', [1, 0, 2], lambda _: next(responses), quiet))
        rows = self.room.events[-1]['rows']
        self.assertTrue(all(r['decision']['alternative'] is None for r in rows))
        self.assertEqual(sum(r['step'] is not None for r in rows), 1)
        again = live.Room(self.path)
        self.assertTrue(again.resume(readonly=True))
        self.assertEqual(live.model_id(again.student), live.model_id(self.room.student))

    def test_pause_and_resume_same_decision_without_double_credit(self):
        screens = []
        replies = iter(('1', 'q'))
        self.assertFalse(self.room.start(0, '风', [1, 0, 2], lambda _: next(replies), screens.append))
        data = self.path.read_bytes()
        paused = live.Room(self.path)
        self.assertFalse(paused.resume(lambda _: self.fail('unexpected'), quiet, readonly=True))
        self.assertEqual(self.path.read_bytes(), data)
        self.assertEqual(live.model_id(paused.student), live.model_id(self.room.student))
        self.assertIn('教学 1 位', paused.report())
        resumed = []
        again = live.Room(self.path)
        self.assertTrue(again.resume(two, resumed.append))
        self.assertEqual(resumed[0], screens[-1])
        self.assertFalse(again.review(1, lambda _: 'q', quiet))
        end = live.Room(self.path)
        self.assertTrue(end.resume(two, quiet))
        self.assertEqual(end.games, 3)
        self.assertEqual(live.model_id(end.student), live.model_id(again.student))

    def test_archive_expansion_and_axis_separation(self):
        for j in range(7):
            self.assertTrue(self.room.start(int(j == 6), '青', [0, 1, 0], two, quiet))
        self.assertTrue(self.room.review(1, two, quiet))
        s = self.room.student
        self.assertNotIn('shared', vars(s))
        self.assertEqual(s.memory(), 2*384+24)
        self.assertEqual(s.latest, {'时间·青': 5, '区域·青': 6})
        self.assertEqual(self.room.lessons[-1]['mixture']['switch'], {})
        again = live.Room(self.path)
        self.assertTrue(again.resume(readonly=True))
        self.assertEqual(again.report(), self.room.report())
        self.assertEqual(live.model_id(again.student), live.model_id(s))

    def test_frozen_readout_checked_even_for_zero_anchor(self):
        with patch.object(self.menu, 'menu', return_value=np.zeros((16, 3))):
            self.assertTrue(self.room.start(0, '空', [1, 0, 0], two, quiet))
            event = self.room.events[0]
            self.assertAlmostEqual(self.room.student.read(0)[9], 0.)
            self.assertLessEqual(event['mixture']['drift'], 1.e-10)
            with patch.object(self.room.student.learner, 'recall', return_value=np.array([.1, 0., 0.])):
                with self.assertRaisesRegex(ValueError, '读出发生变化'):
                    self.room._sealed(event)

    def test_skip_restores_meta_weights_and_rolls_back(self):
        self.room.start(0, '甲', [0, 0, 1], two, quiet)
        self.room.start(0, '甲', [0, 1, 0], two, quiet)
        prior = live.model_id(self.room.student)
        for label in ('甲', '乙'):
            self.assertTrue(self.room.start(0, label, [1, 0, 0], lambda _: 's', quiet))
            self.assertEqual(live.model_id(self.room.student), prior)
            self.assertEqual(self.room.events[-1]['end']['index'], 0)
        self.assertEqual(len(self.room.lessons), 2)
        self.assertEqual(self.room.games, 8)
        reloaded = live.Room(self.path)
        self.assertTrue(reloaded.resume(readonly=True))
        self.assertEqual(reloaded.report(), self.room.report())

    def test_bound_weights_permissions_and_concurrent_writers(self):
        with self.assertRaises(ValueError):
            live.Room(live.ROOT/'unused.json', new=True)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.room.data['weights']['more'], self.menu.fingerprints)
        with self.assertRaises(ValueError):
            live.Room(self.path, new=True)
        other = live.Room(self.path)
        other.resume()
        self.room.start(0, '甲', [0, 0, 1], two, quiet)
        with self.assertRaises(ValueError):
            other.start(1, '乙', [0, 0, 1], two, quiet)
        self.menu.fingerprints['4102'] = 'f'*64
        with self.assertRaises(ValueError):
            live.Room(self.path)

    def test_replay_detects_changed_credit_switch_and_policy(self):
        self.room.start(0, '甲', [1, 0, 0], two, quiet)
        self.room.start(0, '甲', [0, 1, 0], two, quiet)
        raw = self.path.read_bytes()
        for what in ('before', 'after', 'step', 'credit', 'slot', 'switch', 'missing', 'legacy', 'mode', 'other'):
            with self.subTest(edit=what):
                wrapper = json.loads(raw)
                ev = wrapper['data']['events'][1]
                row = ev['rows'][0]
                if what == 'before':
                    row['decision']['credit'][0] += .01
                elif what == 'after':
                    row['step'][3][0] += .01
                elif what == 'step':
                    row['step'][0] += .1
                elif what == 'credit':
                    ev['mixture']['credit'][0] += .01
                elif what == 'slot':
                    ev['rows'][1]['decision']['paid_before'] = 0
                elif what == 'mode':
                    wrapper['data']['policy'] = 'solo'
                elif what == 'other':
                    ev['rows'][1]['decision']['alternative'] = [0, 1, 2]
                elif what == 'switch':
                    ev['mixture']['switch']['previous'] += 1
                elif what == 'missing':
                    del ev['mixture']
                else:
                    wrapper['data']['format'] = live.previous.FORMAT
                wrapper['sha256'] = sha256(live.packed(wrapper['data'])).hexdigest()
                self.path.write_bytes(live.packed(wrapper))
                with self.assertRaises(ValueError):
                    live.Room(self.path).resume(readonly=True)


if __name__ == '__main__':
    unittest.main()
