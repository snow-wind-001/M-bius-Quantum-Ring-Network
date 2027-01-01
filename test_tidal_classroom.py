"""Offline E30 classroom, prospective gates, receipt and risk regression."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis.tidal_query_score import times
from experiments.tidal_classroom import Journal
from experiments.tidal_lora import release
from experiments.tidal_stream import request
from mqr.studies.tidal_arrivals import NEW
from mqr.studies.tidal_guard import Candidate
from mqr.studies.tidal_loop import Evidence
from mqr.studies.tidal_semantic import Semantic
from mqr.studies.tidal_words import OUT


class White:
    def reply(self, board) -> int:
        return board.legal_moves(include_pass=False)[0]


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        x = np.ones((24, 1))
        self.base = Semantic((x, np.zeros((len(x), 4))), 'inject')

    @staticmethod
    def fill(s, index, same=True):
        for k in range(index, index+8):
            for a in (0, 1):
                s.buffer.append(Evidence(a, (k,), a if same else 1-a))
        s.update()

    def test_prospectively_better_shadow_can_enter(self):
        s = Candidate(self.base)
        self.fill(s, 0, False)
        shadow = s.shadow.copy()
        self.assertFalse(s.w.any())
        self.fill(s, 8, False)
        np.testing.assert_array_equal(shadow, s.w)
        self.assertEqual(s.decisions[-1]['candidate'], 16)
        self.assertEqual(s.decisions[-1]['live'], 0)
        self.assertEqual(s.scores[23, 0], 1.)

    def test_future_conflict_holds_global_weights(self):
        s = Candidate(self.base)
        self.fill(s, 0, False)
        self.fill(s, 8)
        np.testing.assert_array_equal(s.w, self.base.w)
        self.assertEqual(len(s.known), 32)
        self.assertEqual(s.decisions[-1]['live'], 16)
        self.assertEqual(s.decisions[-1]['candidate'], 0)

    def test_private_only_retains_unregistered_behavior(self):
        s = Candidate(self.base, 'ledger')
        before = s.scores[16:].copy()
        self.fill(s, 0, False)
        self.fill(s, 8, False)
        np.testing.assert_array_equal(s.scores[16:], before)
        self.assertTrue((s.scores[:16, 0]>0).all())
        self.assertIsNone(s.shadow)

    def test_lora_no_release_with_poor_composition(self):
        s = json.loads((OUT/'tidal_lora.json').read_bytes())['study']
        for row in s.values():
            self.assertFalse(release(row))
        self.assertEqual(s['compose']['installed_flips'], 0)
        self.assertEqual(s['compose']['fit']['hits'], 128)

    def test_threshold_and_censor(self):
        ok = np.array([[1, 0, 1], [0, 0, 0], [0, 1, 0]], bool)
        first, stable = times(ok)
        np.testing.assert_array_equal(first, [0, 97, 8])
        np.testing.assert_array_equal(stable, [16, 97, 97])
        self.assertTrue(request(np.array([0, .35, 0, 0])))
        self.assertFalse(request(np.array([0, .350001, 0, 0])))


class JournalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'room'
        self.room = Journal(self.path, 300530, White())

    def call(self, op, **options):
        return self.room.handle(dict(version=self.room.version, op=op, **options))

    def play(self, word=NEW[0], start=0, mode='teach'):
        return self.call('play', signal=[start, mode], text=word)

    def test_restore_pending_and_correct(self):
        state = self.play()
        self.assertTrue(state['pending'])
        replay = Journal(self.path, 0, White())
        self.assertEqual(replay.view(), state)
        self.call('mark', correct=False)
        corrected = self.call('correct')
        self.assertEqual(corrected['known'], 129)
        self.assertEqual(corrected['paid'], 1)
        self.assertEqual(corrected, Journal(self.path, 0, White()).view())

    def test_conflict_rejected_before_save(self):
        state = self.play('换成另一方。')
        self.assertEqual(state['last']['end'], 1)
        saved = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.call('mark', correct=False)
        self.assertEqual(saved, self.path.read_bytes())
        self.assertEqual(state, self.room.view())
        self.assertEqual(self.call('skip')['known'], 128)

    def test_confirmed_flip_in_new_unpaid_dialogue(self):
        for a in (0, 1):
            line = self.play(start=a)
            self.call('mark', correct=line['last']['end']!=a)
        s = self.play(NEW[0]+'\n先别动，保留我选的颜色。', 1, 'auto')
        self.assertFalse(s['pending'])
        self.assertEqual((s['last']['end'], s['paid'], s['maps']), (0, 2, 65))

    def test_blind_termination_isolation_and_replay(self):
        before = self.room.tutor.s.w.copy()
        for i in range(16):
            s = self.play(NEW[i], i%2, 'blind')
        self.assertTrue(s['last']['closed'])
        self.assertEqual((s['games'], s['paid'], s['known']), (1, 0, 128))
        np.testing.assert_array_equal(self.room.tutor.s.w, before)
        self.assertEqual(Journal(self.path, 0, White()).view(), s)
        self.assertEqual(self.play()['turn'], 1)

    def test_guards_bad_state_and_stale_version(self):
        with self.assertRaises(ValueError):
            self.play(start=True)
        with self.assertRaises(ValueError):
            self.play(word='  ')
        with self.assertRaises(ValueError):
            self.room.handle(dict(version='old', op='play'))
        self.assertFalse(self.path.exists())


if __name__=='__main__':
    unittest.main()
