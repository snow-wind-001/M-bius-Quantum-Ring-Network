"""Offline E46 terminal tests. No checkpoints, network, engine or human answers."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import strait46_coach_check as checkup
from experiments import strait46_coach as live
from experiments.estuary38_coach import packed


def quiet(_: str) -> None:
    pass


def choose(_: str) -> str:
    return '2'


class Menu:
    """Synthetic 16-point, nine-view input determined only by the public board."""

    def __init__(self):
        self.fingerprints = {'4101': 'a'*64, '4102': 'b'*64}

    def menu(self, history: list, axis: int, explicit: int, points: list) -> np.ndarray:
        assert (axis, explicit) == (0, -1)
        return np.random.default_rng(46613+sum(points)+sum(history)).uniform(-.5, .5, (16, 9))


class TestSwitchCoach(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory(prefix='strait46-test-')
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'class.json'
        self.menu = Menu()
        for guard in (patch.object(live.previous, '_predictor', return_value=self.menu),
                      patch.object(live.previous, 'local_encoder', side_effect=AssertionError),
                      patch.object(live.previous.env, 'SayuriGTPClient', side_effect=AssertionError),
                      patch.object(live.previous.env.lang, 'load', side_effect=AssertionError)):
            guard.start()
            self.addCleanup(guard.stop)
        self.room = live.Room(self.path, new=True)
        self.assertTrue(self.room.resume())

    def test_no_hidden_labels_and_committed_before_answer(self) -> None:
        def reply(_):
            data = json.loads(self.path.read_bytes())['data']
            event = data['events'][-1]
            self.assertFalse(set(event) & {'truth', 'rule', 'side', 'target', 'time', 'phase'})
            row = event['rows'][-1]
            self.assertIsNone(row['bit'])
            self.assertIsNone(row['after'])
            self.assertIsNone(row['step'])
            d = checkup.committed(self.room)
            self.assertEqual(d['before'], live.model_id(self.room.student))
            self.assertEqual(d['paid_before'], d['turn'])
            return '1'
        self.assertTrue(self.room.start('甲', '看这一个点', [1., 0., 0.], reply, quiet))
        self.assertNotIn('看这一个点', self.path.read_text())
        event = self.room.events[0]
        self.assertTrue(2 <= event['end']['bill']['updates'] <= 4)
        self.assertEqual(len(event['rows']), 8)
        self.assertEqual(event['end']['history'][-2:], [100, 100])
        self.assertEqual(event['closure']['model'], live.model_id(self.room.student))
        self.assertIn('来源权重', self.room.report())

    def test_interruption_restores_route_and_does_not_double_bill(self) -> None:
        self.room.start('甲', '看本点', [1, 0, .3], choose, quiet)
        sequence = iter(('1', 'q'))
        self.assertFalse(self.room.start('甲', '另一说法', [1, 0, .1], lambda _: next(sequence), quiet))
        initial = self.path.read_bytes()
        pending = checkup.committed(self.room)
        peek = live.Room(self.path)
        self.assertFalse(peek.resume(readonly=True))
        self.assertEqual(self.path.read_bytes(), initial)
        self.assertEqual(checkup.committed(peek), pending)
        other = live.Room(self.path)

        def answer(_):
            if len(other.student.cards) == 1:
                self.assertEqual(checkup.committed(other), pending)
            return '2'
        self.assertTrue(other.resume(answer, quiet))
        self.assertEqual(other.events[-1]['rows'][0]['bit'], 0)
        self.assertEqual(other.events[-1]['rows'][1]['bit'], 1)
        self.assertEqual(other.events[-1]['end']['bill']['updates'],
                         sum(row['bit'] >= 0 for row in other.events[-1]['rows']))
        view = live.Room(self.path)
        self.assertTrue(view.resume(readonly=True))
        self.assertEqual(view.report(), other.report())
        with self.assertRaises(ValueError):
            view.review(1, choose, quiet)

    def test_skips_and_single_reply_respect_budget(self) -> None:
        with patch.object(self.menu, 'menu', return_value=np.zeros((16, 9))):
            replies = iter(['s', '1', 's', '1', '1', '1'])
            self.room.start('甲', '本点', [0]*3, lambda _: next(replies), quiet)
            rows = self.room.events[-1]['rows']
            self.assertEqual([r['bit'] for r in rows], [-1, 0, -1, 0, 0, 0, -2, -2])
            replies = iter(['s']*7 + ['1'])
            self.room.start('甲', '本点', [0]*3, lambda _: next(replies), quiet)
            self.assertEqual(self.room.events[-1]['end']['bill']['updates'], 1)
            self.assertEqual(len(self.room.lessons), 2)

    def test_no_answers_restore_source_and_every_block_after_growth(self) -> None:
        for k in range(7):
            self.room.start('乙', ['本点', '斜邻'][k % 2], [2, .1, 1], choose, quiet)
        self.assertEqual(len(self.room.student.blocks), 2)
        self.assertEqual(self.room.student.memory(), 2*6*23*8+3*8)
        for j, event in enumerate(self.room.lessons):
            p = np.array(event['end']['post'])
            np.testing.assert_allclose(self.room.student.recall(j), p[:9]-p[9:], atol=1.e-12, rtol=0.)
        prior = live.model_id(self.room.student)
        self.assertTrue(self.room.start('丙', '不购买', [2]*3, lambda _: 's', quiet))
        self.assertEqual(self.room.events[-1]['end']['index'], 0)
        self.assertEqual(self.room.events[-1]['closure'], dict(route=None, model=prior))
        self.assertTrue(self.room.review(1, choose, quiet))
        self.assertEqual(self.room.events[-1]['end']['bill']['updates'], 0)
        self.assertEqual(live.model_id(self.room.student), prior)
        self.assertEqual(self.room.games, 9)
        self.assertEqual(len(self.room.lessons), 7)

    def test_route_and_zone_are_in_checkpoint(self) -> None:
        self.room.start('晨风', '单点', [1, 2, 3], lambda _: 'q', quiet)
        student = self.room.student
        prior = live.model_id(student)
        for field in ('route', 'zone'):
            altered = deepcopy(student)
            getattr(altered, field)[:2] += [.001, -.001]
            self.assertNotEqual(live.model_id(altered), prior)

    def test_incompatible_storage_or_stale_writer_rejected(self) -> None:
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        old = live.Room(self.path)
        old.resume()
        with self.assertRaises(ValueError):
            live.previous.Room(self.path)
        self.room.start('甲', '单点', [0]*3, choose, quiet)
        with self.assertRaises(ValueError):
            old.start('乙', '十字', [0]*3, choose, quiet)
        self.menu.fingerprints['4101'] = '0'*64
        with self.assertRaises(ValueError):
            live.Room(self.path)
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            live.Room(self.path)

    def test_invalid_ledger_even_with_recomputed_digest(self) -> None:
        self.room.start('甲', '看单点', [1, 0, 0], choose, quiet)
        original = self.path.read_bytes()
        for field in ('closure', 'route', 'before', 'after', 'choice', 'policy', 'format'):
            with self.subTest(field=field):
                saved = json.loads(original)
                data = saved['data']
                event = data['events'][0]
                row = event['rows'][0]
                if field == 'closure':
                    event.pop('closure')
                elif field == 'route':
                    event['closure']['route'][0] += .02
                elif field == 'before':
                    row['decision']['before'] = '0'*64
                elif field == 'after':
                    row['after'] = '0'*64
                elif field == 'choice':
                    row['decision']['action'] ^= 1
                elif field == 'policy':
                    data['policy'] = 'reset'
                else:
                    data['format'] = live.previous.FORMAT
                saved['sha256'] = sha256(packed(data)).hexdigest()
                self.path.write_bytes(packed(saved))
                with self.assertRaises(ValueError):
                    live.Room(self.path).resume(readonly=True)

    def test_script_recovery_review_and_skill_recall(self) -> None:
        path = self.path.parent/'demo.json'
        scores = {text: [1, .1, 2] for text in checkup.FIRST+checkup.OTHER}

        def reply(j, d):
            return str(1+(j + d['turn']) % 2)
        pause = checkup.before(path, scores, reply)
        room = checkup.after(path, scores, reply)
        fixture = dict(script=checkup.metadata(), pause_sha=sha256(pause).hexdigest(),
                       language=dict(scores=scores, tokens=1), journal=room.data)
        summary = checkup.verify(self.path.parent/'replay.json', fixture)
        self.assertEqual(summary['games'], 13)
        self.assertEqual(summary['sealed'], 9)
        self.assertEqual(len(summary['lessons']), 9)
        self.assertTrue(summary['resumed'])
        self.assertTrue(summary['review_unchanged'])
        self.assertTrue(summary['skipped_rolled_back'])
        self.assertGreaterEqual(summary['teacher_calls'], 54)
        self.assertEqual(checkup.decisions([1/18]*18), [-1]*4)


class TestCoachAblation(unittest.TestCase):
    def test_conditional_likelihood_score_and_route_weights(self) -> None:
        from analysis.strait46_coach_audit import posteriors

        rng = np.random.default_rng(46009)
        priors = rng.dirichlet(np.ones(3), size=3)
        zone = rng.dirichlet(np.ones(3))
        receipts = rng.normal(size=(4, 9))
        values, routes, likelihood = posteriors(priors, zone, receipts)
        np.testing.assert_allclose(routes[0], [.60, .25, .15], atol=1.e-14)
        np.testing.assert_allclose(values.sum(-1), 1., atol=1.e-14)
        np.testing.assert_allclose(values[0, 0], values[0, 1], atol=1.e-14)
        for k in range(4):
            for i in range(18):
                score = 1.
                for r in receipts[:k+1]:
                    signed = r[i % 9]*(1 if i < 9 else -1)
                    score *= .5+.47*np.tanh(6*signed)
                self.assertAlmostEqual(likelihood[k, i], score)

    def test_compatible_single_hypotheses_and_ties(self) -> None:
        from analysis.strait46_coach_audit import compatible

        deltas = np.array([[0., .2, .3], [-.2, .3, -.2]])
        ok = compatible(deltas, np.array([1, 0]), np.array([True, False]))
        np.testing.assert_array_equal(ok, [True, False, True, False, False, False])
        np.testing.assert_array_equal(compatible(deltas, np.array([1, 0]), np.array([False, False])),
                                      [False, False, True, False, False, False])

    def test_second_query_gap_is_conditional_total_variation(self) -> None:
        from analysis.strait46_coach_fork import disagreement

        rng = np.random.default_rng(46602)
        priors = rng.dirichlet(np.ones(3), size=2)
        zone = rng.dirichlet(np.ones(3))
        delta = rng.normal(size=(120, 9))
        first = rng.normal(size=9)
        k, estimates = disagreement(delta, first, priors, zone)
        centered = .94*np.tanh(6*delta)
        initial = .94*np.tanh(6*first)
        direct = np.empty((2, 120))
        for j in range(2):
            direct[j] = .5+.5*(centered*initial)@np.outer(priors[j], zone).ravel()
        np.testing.assert_allclose(estimates, direct, atol=1.e-14)
        self.assertEqual(k, int(np.argmax(np.abs(direct[0]-direct[1]).round(10))))
        self.assertEqual(disagreement(np.zeros_like(delta), first, priors, zone)[0], 0)
        self.assertEqual(disagreement(delta, first, np.stack([priors[0]]*2), zone)[0], 0)


    def test_information_can_ignore_the_only_difference_between_sources(self) -> None:
        from analysis.strait46_coach_split import bounds

        u = np.array([[.8, .1, .1], [.1, .8, .1]])
        clocks = np.array([[.1, .1, .9], [.3, .3, .3], [.1, .9, .5]])
        gap, info, tv, quadratic = bounds(u, clocks)
        self.assertAlmostEqual(gap[0], 0.)
        self.assertGreater(info[0], .01)
        self.assertAlmostEqual(info[1], 0.)
        self.assertAlmostEqual(gap[2], tv[2])
        self.assertTrue(np.all(gap**2 <= quadratic**2 + 1.e-14))

    def test_second_question_alone_uses_the_new_objective(self) -> None:
        from analysis.strait46_coach_fork import Contrast, INDEX
        from mqr.studies.strait46_student import Student

        model = Contrast()
        original = Student()
        pts = list(range(16))
        x = np.random.default_rng(4687).normal(size=(16, 9))
        for j in range(INDEX+1):
            for student in (model, original):
                student.begin('乙', '看本点', np.array([1., .3, .2]))
            self.assertEqual(model.choose(x, pts), original.choose(x, pts))
            for student in (model, original):
                student.update(x[0]-x[1], 1)
            q = model.choose(x, pts)
            old = original.choose(x, pts)
            self.assertEqual(model.count, 2)
            self.assertEqual(hasattr(model, 'probe'), j == INDEX)
            if j < INDEX:
                self.assertEqual(q, old)
            for student in (model, original):
                student.update(x[1]-x[2], 0)
                student.seal()
        np.testing.assert_allclose(model.blocks, original.blocks, atol=0., rtol=0.)


if __name__ == '__main__':
    unittest.main()
