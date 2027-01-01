"""Offline causal, payment and snapshot audits for the two-decision teaching stream."""
from __future__ import annotations

import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments import relay_live
from mqr.studies.relay_arena import Arena, panel
from mqr.studies.relay_session import Session
from mqr.studies.relay_student import Learner, Query, design


def modified(payload: bytes, change) -> bytes:
    """Apply one controlled corruption without allowing object deserialization."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = json.loads(str(arrays['meta']))
    change(arrays, metadata)
    arrays['meta'] = json.dumps(metadata)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


class RelaySessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(77530)
        self.queries = [Query(c.copy(), 0., 1.) for c in np.eye(12)]
        self.states = {4: self.rng.normal(size=(16, 2, 4))}
        self.y = np.where(self.states[4][:, 0, 0] >= 0, 1, -1)
        ids = np.arange(100)
        side = np.column_stack([np.where(ids >= 50, 1., -1.),
                                np.where(ids % 10 >= 5, 1., -1.)])
        self.event = np.stack((side, side))
        self.version = 'unit-fixture-v1'

    def locked(self, use_prior: bool = True) -> Session:
        s = Session(Learner(4, gates=(4,), shared=.25), self.version, use_prior)
        for _ in range(4):
            s.observe(self.states, self.queries[0], self.y)
        # This exact source direction predicts the current rows before the next update.
        s.archive(self.states, self.queries[0], self.y, np.eye(8)[0])
        self.assertEqual(len(s.saved), 1)
        self.assertTrue(s.student.anchors)
        return s

    def test_pending_multiple_queues_restore_future_trajectory(self) -> None:
        for enabled in (True, False):
            with self.subTest(prior=enabled):
                s = self.locked(enabled)
                for j, n in [(1, 7), (2, 11)]:
                    for i in range(n):
                        s.delay(self.states[4][i], self.queries[j], int(self.y[i]))
                self.assertEqual((s.paid, s.pending(), s.student.n), (82, 18, 64))
                r = Session.load(s.dump(), self.version)
                self.assertEqual(r.pending(), 18)
                self.assertEqual(len(r.queued), 2)
                self.assertEqual(len(r.student.directions), int(enabled))
                self.assertFalse(np.shares_memory(s.student.w, r.student.w))
                # Pay another principal window, then complete the queues in reverse order.
                for session in (s, r):
                    session.observe(self.states, self.queries[3], -self.y)
                    for j, n in [(2, 11), (1, 7)]:
                        for i in range(n, 16):
                            session.delay(self.states[4][i], self.queries[j], int(self.y[i]))
                    self.assertEqual((session.paid, session.pending(), session.student.n), (112, 0, 112))
                    self.assertEqual(len(session.student.log), 7)
                np.testing.assert_array_equal(s.student.w, r.student.w)
                self.assertEqual(s.student.log, r.student.log)
                self.assertEqual(s.student.bindings, r.student.bindings)
                x = design(self.states[4])
                for q in self.queries:
                    np.testing.assert_array_equal(s.student.score(x, q), r.student.score(x, q))

    def test_restore_before_gate_lock(self) -> None:
        s = Session(Learner(4, gates=(0, 2, 4)), self.version)
        states = {k: self.rng.normal(size=(16, 2, 4)) for k in (0, 2, 4)}
        s.observe(states, self.queries[0], self.y)
        with self.assertRaises(ValueError):
            s.delay(states[4][0], self.queries[1], 1)
        r = Session.load(s.dump(), self.version)
        self.assertEqual(s.student.search.risk, r.student.search.risk)
        self.assertEqual(s.student.search.seen, 16)
        for k in states:
            np.testing.assert_array_equal(s.student.search.probes[k], r.student.search.probes[k])
        for _ in range(3):
            for session in (s, r):
                session.observe(states, self.queries[0], self.y)
        self.assertFalse(r.student.search.probes)
        self.assertEqual(s.student.search.selected, r.student.search.selected)
        np.testing.assert_array_equal(s.student.w, r.student.w)

    def test_reject_wrong_feature_schema_ledger_and_floor(self) -> None:
        payload = self.locked().dump()
        with self.assertRaises(ValueError):
            Session.load(payload, self.version + '-other-cache')
        for case, corruption in {
            'schema': lambda _, m: m.update(version=-1),
            'ledger': lambda _, m: m.update(paid=65),
            'weight': lambda a, _: a['w'].fill(np.nan),
            'floor': lambda a, _: a['floor0'].fill(1e5),
        }.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                Session.load(modified(payload, corruption), self.version)

    def test_invalid_pending_payload_is_rejected(self) -> None:
        s = self.locked()
        s.delay(self.states[4][0], self.queries[1], 1)
        s.delay(self.states[4][1], self.queries[2], -1)
        payload = s.dump()
        for case, corruption in {
            'bad_target': lambda a, _: a.update(y0=np.array([0])),
            'bad_shape': lambda a, _: a.update(states0=np.zeros((1, 2, 2))),
            'missing_state': lambda a, _: a.update(states0=np.zeros((0, 2, 4))),
            'bad_state': lambda a, _: a['states0'].fill(np.nan),
            'bad_cue': lambda a, _: a['cue0'].fill(np.nan),
            'cue_width': lambda a, _: a.update(cue0=np.ones(3)),
            'duplicate_key': lambda a, _: a.update(cue1=a['cue0'].copy()),
            'bad_bias': lambda _, m: m['pending'][0].__setitem__(0, float('nan')),
            'bad_scale': lambda _, m: m['pending'][0].__setitem__(1, float('inf')),
        }.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                Session.load(modified(payload, corruption), self.version)

        # Keep the payment total internally consistent. A pending queue still
        # cannot have zero examples or contain an entire ready-to-learn window.
        for n in (0, 16):
            def change_length(arrays, metadata):
                arrays['states0'] = np.zeros((n, 2, 4))
                arrays['y0'] = np.ones(n)
                metadata['paid'] += n - 1
            with self.subTest(pending=n), self.assertRaises(ValueError):
                Session.load(modified(payload, change_length), self.version)

    def test_invalid_delay_does_not_consume_feedback(self) -> None:
        s = self.locked()
        row = self.states[4][0]
        q = self.queries[1]
        for bad, query, sign in [
            (row, q, 0), (row[:, :-1], q, 1), (row * np.nan, q, -1),
            (row, Query(q.cue * np.nan, 0., 1.), 1),
            (row, Query(q.cue, np.nan, 1.), -1), (row, Query(q.cue, 0., np.inf), 1),
        ]:
            with self.assertRaises(ValueError):
                s.delay(bad, query, sign)
            self.assertEqual((s.paid, s.pending(), s.student.n), (64, 0, 64))

    def test_both_answers_locked_before_update_and_offline_scoring(self) -> None:
        s = Session(Learner(2, gates=(4,), shared=0.), self.version)
        for _ in range(4):
            s.observe({4: np.zeros((16, 2, 2))}, self.queries[4], np.tile([1, -1], 8))
        ep = Arena(6612, self.event).draw(6)
        old = design(ep.states[4])
        decisions = []
        score = s.student.score

        def record(x, q):
            decisions.append((s.paid, s.student.n, x.copy()))
            return score(x, q)

        with patch.object(s.student, 'score', side_effect=record):
            _, _, receipt = relay_live.interact(s, ep, self.queries[8], 8, 0, self.queries, self.event)
        self.assertEqual([(a, b) for a, b, _ in decisions], [(64, 64), (64, 64)])
        # Gate 4 masks the later moves. Only the action-dependent query can differ.
        for _, _, x in decisions:
            np.testing.assert_array_equal(x, old)
        self.assertEqual(receipt['move'], [1]*16)
        self.assertEqual(receipt['chosen2'], [1]*16)
        self.assertEqual(receipt['follow'], [0]*16)
        self.assertEqual(sum(receipt['correct']), 8)
        self.assertEqual(sum(receipt['correct2']), 8)
        self.assertEqual((receipt['paid'], receipt['queued'], receipt['terminal']), (96, 0, 16))
        snapshot = s.dump()
        offline = relay_live.test_accuracy(s.student, self.queries[8], 8, (ep.moves[:, :4], ep.states))
        self.assertEqual(offline, 1.)
        self.assertEqual(s.dump(), snapshot)
        self.assertEqual(sum(receipt['correct']), 8)

    def test_held_out_labels_cannot_change_future_training(self) -> None:
        seed = 6601
        arena = Arena(seed, self.event)
        progress, terminal = panel(arena, (2,)), panel(arena, (2,))
        windows = [[arena.draw(2) for _ in range(8 if ax is None else 4)]
                   for _, ax in relay_live.schedule(seed)]
        forms = [self.queries] * 6
        data = progress, terminal, windows
        baseline = relay_live.study(seed, True, self.event, forms, data, self.version)
        with patch.object(relay_live, 'test_accuracy', return_value=0.):
            alternate = relay_live.study(seed, True, self.event, forms, data, self.version)
        self.assertEqual(baseline['trace'], alternate['trace'])
        self.assertEqual(baseline['paid'], 1024)
        self.assertEqual(baseline['metrics']['online'], alternate['metrics']['online'])
        self.assertEqual(baseline['metrics']['follow'], alternate['metrics']['follow'])
        self.assertEqual(alternate['metrics']['combo'], 0.)
        for original, changed in zip(baseline['actions'], alternate['actions']):
            self.assertEqual(original['history'], changed['history'])

    @unittest.skipUnless((Path(__file__).parent/'analysis/results/relay_live.json').is_file(),
                         'Stored research record not present')
    def test_stored_payments_actions_and_metric_denominators(self) -> None:
        path = Path(__file__).parent/'analysis/results/relay_live.json'
        data = json.loads(path.read_text())
        for stream in data['records']:
            paid, queues = 0, np.zeros(4, dtype=int)
            online, second, both, wait, terminal = [], [], [], [], []
            for phase in stream['actions']:
                follow = phase['second_axis'] is not None
                if follow:
                    expected = next((i*16 for i, value in enumerate(phase['curve'])
                                     if value >= .8), None)
                    self.assertEqual(phase['n80'], expected)
                    wait.append(64 if phase['n80'] is None else phase['n80'])
                    terminal.append(phase['end'][0])
                for log in phase['history']:
                    paid += 16
                    if follow:
                        paid += 16
                        queues += np.bincount(log['follow'], minlength=4)
                        np.testing.assert_array_equal(np.array(log['follow']) % 2,
                                                      np.array(log['move']) < 0)
                        online.extend(log['correct'])
                        second.extend(log['correct2'])
                        both.extend(np.array(log['correct']) * log['correct2'])
                    self.assertEqual(log['paid'], paid)
                    self.assertEqual(log['queued'], int((queues % 16).sum()))
            self.assertEqual(paid, stream['paid'])
            self.assertEqual(paid, 1024)
            self.assertEqual(len(online), 256)
            self.assertEqual(stream['cost']['labels'] + stream['metrics']['pending'], paid)
            self.assertEqual(stream['cost']['labels'], 16 * len(stream['trace']))
            if 'paid_wait' in stream['metrics']:
                self.assertEqual(stream['metrics']['paid_wait'], 2 * np.mean(wait))
            for key, values in [('online', online), ('follow', second), ('same_episode', both),
                                ('wait', wait), ('combo', terminal)]:
                self.assertEqual(stream['metrics'][key], np.mean(values))


if __name__ == '__main__':
    unittest.main()
