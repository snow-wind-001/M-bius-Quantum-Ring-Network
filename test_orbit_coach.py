"""Offline E10 transactions. Synthetic exact atoms on legal 10x10 histories, no model downloads."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.orbit_arena import draw
from mqr.studies.orbit_coach import Coach
from mqr.studies.orbit_language import bodies
from test_orbit_student import Q, student


def render(score: np.ndarray) -> dict:
    """Local deterministic replacement for the native vocabulary display only."""
    return dict(signed=np.where(score >= 0, 1, -1).tolist(), scores=score.tolist())


def event_table() -> np.ndarray:
    """On opposing quadrant pairs, second-minus-first equals the first point's signs."""
    idx = np.arange(100)
    points = np.column_stack((np.where(idx >= 50, -.5, .5), np.where(idx % 10 >= 5, -.5, .5)))
    return np.stack([points, points])


class CoachTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = student().source
        self.event = event_table()
        self.coach = Coach(self.source, 'fixture', self.event)
        self.initial = self.coach.status()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)/'new.e10'
        self.exam = draw(11113, 30)

    def serve(self, coach: Coach, question: int, body: str) -> dict:
        coach.observe(self.exam.moves.tolist(), False)
        return coach.ask(body, Q[question], render)

    def lesson(self, coach: Coach, nick: int = 0, slot: int = 1, reverse: bool = False) -> None:
        coach.begin()
        for j in range(12):
            ep = draw(11070+20*nick+j, 2*(j % 6))
            coach.observe(ep.moves.tolist(), True)
            k = int(j >= 8)
            q, body = Q[4+2*nick+k], bodies('TP'[k], nick)
            if j in (1, 8):
                with self.assertRaises(ValueError):
                    coach.ask(bodies('TP'[1-k], nick), Q[4+2*nick+1-k], render)
                self.assertTrue(coach.status()['staged'])
            response = coach.ask(body, q, render)
            rows = response['requested']
            self.assertEqual(len(rows), 4 if k else 2)
            y = ep.truth[:, slot, 0]*(-1 if k and reverse else 1)
            verdicts = (np.array(response['signed'])[rows] == y[rows]).tolist()
            result = coach.feedback(response['commitment'], verdicts)
            self.assertEqual((result['window'], result['paid'], result['ready']),
                             (j+1, len(rows), j == 11))
        self.assertEqual(coach.status()['pending_paid'], 32)

    def test_staging_checks_legality_and_does_not_keep_mutable_input(self) -> None:
        c = self.coach
        with self.assertRaises(RuntimeError):
            c.ask('old', Q[0], render)
        moves = self.exam.moves.tolist()
        with self.assertRaises(ValueError):
            c.observe(moves, True)
        for bad in ([], moves+[moves[0]], [moves[0][:10]], [moves[0][:13]], [[0]*12],
                    [[101]+moves[0][1:]], [moves[0], moves[1][:-2]]):
            with self.assertRaises(ValueError):
                c.observe(bad, False)
            self.assertEqual(c.status(), self.initial)
        info = c.observe(moves, False)
        self.assertEqual((info['rows'], info['rings']), (16, 1))
        moves[0][:] = [0]*len(moves[0])
        with self.assertRaises(RuntimeError):
            c.begin()
        with self.assertRaises(RuntimeError):
            c.observe(moves, False)
        answer = c.ask('old', Q[0], render)
        self.assertEqual(answer, self.serve(c, 0, 'old'))
        self.assertEqual(answer['requested'], [])
        self.assertEqual(c.status(), self.initial)

    def test_render_failure_and_verdict_retry_keep_same_committed_decision(self) -> None:
        c = self.coach
        c.begin()
        with self.assertRaises(RuntimeError):
            c.begin()
        with self.assertRaises(ValueError):
            c.observe(self.exam.moves[:15].tolist(), True)
        c.observe(self.exam.moves.tolist(), True)
        for old in (Q[0], Q[10]):
            with self.assertRaises(ValueError):
                c.ask('cannot teach this', old, render)
        def broken_display(_score: np.ndarray) -> dict:
            raise ArithmeticError('Native choices differ from the proposed actions')

        with self.assertRaises(ArithmeticError):
            c.ask('Falcon', Q[4], broken_display)
        self.assertTrue(c.status()['staged'])
        self.assertFalse(c.status()['outstanding'])
        self.assertEqual(c.paid_bits, [])
        reply = c.ask('Falcon', Q[4], render)
        mask = np.random.default_rng(c.seed).permutation(16) < 2
        self.assertEqual(reply['requested'], np.flatnonzero(mask).tolist())
        self.assertEqual(reply['signed'], [1]*16)
        token = reply['commitment']
        self.assertTrue(c.status()['outstanding'])
        self.assertFalse(c.status()['staged'])
        with self.assertRaises(RuntimeError):
            c.observe(self.exam.moves.tolist(), False)
        with self.assertRaises(ValueError):
            c.publish(self.output)
        for key, values in ((token+'bad', [True, True]), (token, [True]), (token, [1, 0])):
            with self.assertRaises(ValueError):
                c.feedback(key, values)
            self.assertTrue(c.status()['outstanding'])
            self.assertEqual(c.status()['pending_paid'], 0)
            self.assertEqual(len(c.paid_bits), 1)
        verdict = c.feedback(token, [True, False])
        self.assertEqual(verdict, dict(hits=1, paid=2, window=1, ready=False))
        with self.assertRaises(ValueError):
            c.feedback(token, [True, False])
        self.assertEqual(c.status()['pending_paid'], 2)
        self.assertEqual(c.status()['paid'], self.initial['paid'])

    def test_durable_restore_and_unchanged_old_endpoint(self) -> None:
        c = self.coach
        old = [(0, 'old'), (10, 'David'), (9, bodies('H', 0))]
        before = [self.serve(c, q, text) for q, text in old]
        self.lesson(c)
        self.assertEqual(before, [self.serve(c, q, text) for q, text in old])
        self.assertEqual(c.status()['registered'], 0)
        self.assertFalse(self.output.exists())
        result = c.publish(self.output)
        blob = self.output.read_bytes()
        self.assertEqual(result['status']['saved'], sha256(blob).hexdigest())
        self.assertEqual(result['decision']['action'], 'expand')
        self.assertEqual(result['status']['paid'], self.initial['paid']+32)
        steps = json.loads(blob[32:])['receipts'][0]['steps']
        self.assertEqual([len(x['bits']) for x in steps], [2]*8+[4]*4)
        for row in steps:
            self.assertEqual(set(row), {'bits', 'paid', 'actions', 'correct'})
        with self.assertRaises(RuntimeError):
            c.begin()
        with self.assertRaises(ValueError):
            Coach(self.source, 'wrong', self.event, blob)
        with self.assertRaises(ValueError):
            Coach(self.source, 'fixture', self.event, blob[:-1])
        resumed = Coach(self.source, 'fixture', self.event, blob)
        np.testing.assert_array_equal(c.student.w, resumed.student.w)
        self.assertEqual(c.student.ledger, resumed.student.ledger)
        for (q, body), ref in zip(old[:2], before[:2]):
            self.assertEqual(self.serve(resumed, q, body), ref)
        held = self.serve(resumed, 9, bodies('H', 0))
        self.assertEqual(held['read'], [1])
        self.assertEqual(held['signed'], self.exam.truth[:, 1, 0].tolist())
        self.lesson(resumed, 1, 0, reverse=True)
        other = self.output.with_name('next.e10')
        receipt = resumed.publish(other)
        self.assertEqual(receipt['decision']['action'], 'freeze')
        self.assertEqual(self.output.read_bytes(), blob)
        latest = Coach(self.source, 'fixture', self.event, other.read_bytes())
        self.assertEqual(latest.status()['lessons'], 2)
        self.assertEqual(latest.status()['registered'], 1)
        self.assertEqual(latest.status()['paid'], self.initial['paid']+64)
        self.assertEqual(self.serve(latest, 9, bodies('H', 0)), held)

    def test_link_failure_no_overwrite_and_retry(self) -> None:
        c = self.coach
        self.lesson(c)
        other = self.output.with_name('occupied.e10')
        other.write_bytes(b'prior content')
        link = self.output.with_name('broken.e10')
        link.symlink_to(self.output)
        for dest in (other, link, self.output.with_suffix('.txt')):
            with self.assertRaises(ValueError):
                c.publish(dest)
        self.assertEqual(other.read_bytes(), b'prior content')
        expected = c.status()
        for name in ('os.fsync', 'os.link', 'restore'):
            with patch('mqr.studies.orbit_coach.'+name, side_effect=OSError('io')):
                with self.assertRaises(OSError):
                    c.publish(self.output)
            self.assertEqual(c.status(), expected)
            self.assertFalse(self.output.exists())
            self.assertEqual(set(self.output.parent.iterdir()), {other, link})
        with patch('mqr.studies.orbit_coach._sync_directory') as sync_dir:
            result = c.publish(self.output)
            sync_dir.assert_called_once_with(self.output)
        self.assertEqual(result['status']['registered'], 1)
        self.assertTrue(self.output.exists())
        with self.assertRaises(ValueError):
            c.publish(self.output.with_name('duplicate.e10'))

    def test_directory_sync_failure_distinguishes_visible_commit(self) -> None:
        c = self.coach
        self.lesson(c)
        with patch('mqr.studies.orbit_coach._sync_directory', side_effect=OSError('io')):
            with self.assertRaisesRegex(OSError, 'Output visible'):
                c.publish(self.output)
        blob = self.output.read_bytes()
        self.assertEqual(c.status()['saved'], sha256(blob).hexdigest())
        self.assertEqual(c.status()['pending_paid'], 0)
        self.assertEqual(c.status()['paid'], self.initial['paid']+32)
        with self.assertRaises(ValueError):
            c.publish(self.output.with_name('duplicate.e10'))
        restored = Coach(self.source, 'fixture', self.event, blob)
        self.assertEqual(restored.student.ledger, c.student.ledger)

    def test_exact_old_key_precedes_alias(self) -> None:
        self.lesson(self.coach)
        self.coach.publish(self.output)
        for i in (0, 10):
            self.coach.observe(self.exam.moves.tolist(), False)
            expected = self.coach.student.respond(self.coach.frame, Q[i], 'Falcon')
            outcome = self.coach.ask('Falcon', Q[i], render)
            self.assertEqual(outcome['read'], [0])
            np.testing.assert_array_equal(outcome['scores'], expected)

    def test_published_outcome_is_detached(self) -> None:
        self.lesson(self.coach)
        result = self.coach.publish(self.output)
        result['decision']['paid'] = 0
        result['decision']['monitor'][0][0] = -1.
        self.assertEqual(self.coach.status()['paid'], self.initial['paid']+32)
        self.assertGreaterEqual(self.coach.student.ledger[-1]['monitor'][0][0], 0.)


class LiveReportTests(unittest.TestCase):
    def test_purchased_verdicts_replayed_from_archived_actions(self) -> None:
        report = Path(__file__).resolve().parent/'analysis/results/orbit_live.json'
        if not report.exists():
            self.skipTest('Local E10 live report not available')
        data = json.loads(report.read_text())
        self.assertEqual(data['before'], data['unpublished'])
        self.assertEqual(len(data['trace']), 12)
        billed = 0
        for j, step in enumerate(data['trace']):
            ep = draw(1040200+j, j % 6*2)
            ep.play(np.asarray(step['answers']))
            ep.reply()
            ep.finish(np.ones(16, dtype=int))
            mask = np.isin(np.arange(16), step['requested'])
            self.assertEqual(np.flatnonzero(mask).tolist(), step['requested'])
            self.assertEqual(int(mask.sum()), 2 if j < 8 else 4)
            y = ep.truth[:, 0, 0]*ep.truth[:, 1, 0]
            verdicts = ep.feedback(y, mask)
            self.assertEqual(verdicts, step['correct'])
            self.assertEqual(step['next'], dict(window=j+1, hits=sum(verdicts),
                                                paid=len(verdicts), ready=j == 11))
            billed += len(verdicts)
        self.assertEqual(billed, 32)
        self.assertEqual(data['end']['status']['paid']-data['start']['paid'], billed)
        self.assertEqual(data['end']['decision']['paid'], billed)
        self.assertEqual(data['end']['decision']['code'], 13)
        for item in data['after']:
            self.assertEqual((item['correct'], item['top'], item['n']), (128, 128, 128))


if __name__ == '__main__':
    unittest.main()
