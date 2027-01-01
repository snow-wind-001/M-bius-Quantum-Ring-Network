"""Offline E10 tests with a synthetic four-atom predecessor and paid windows."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.factor_student import Book
from mqr.studies.orbit_checkpoint import close, receipt, restore, seal
from mqr.studies.orbit_language import bodies
from mqr.studies.orbit_state import Encoder, Frame
from mqr.studies.orbit_student import (
    IDS, MODES, TERMS, Orbit, Trial, compete, features, residual,
)
from mqr.studies.relay_student import Query
from mqr.studies.weave_named import Named, NamedLesson
from test_compose_student import BITS, QUERIES as Q, trained


def student(mode: str = 'grow') -> Orbit:
    """The fixture's five encodings are identical. Break the tie in favor of gate 4."""
    base = trained()
    base.search.selected = 4
    source = Named(Book(base), 9153)
    lesson = NamedLesson(source)
    for j in range(6):
        a, m = lesson.offer(np.arange(16), Q[10+int(j == 5)],
                            'David says' if j < 5 else 'listen to David')
        lesson.feedback(((a[m] >= 0) == (BITS[m, 0] > 0)).tolist())
    if lesson.result['action'] != 'add':
        raise AssertionError('The E9 fixture must have a protected named lesson')
    return Orbit(source, mode)


def history(nick: int = 0) -> np.ndarray:
    """Return twelve [16,3,4] windows, independent of the purchase seed."""
    return np.random.default_rng(7221+nick).choice([-1, 1], (12, 16, 3, 4))


def teach(s: Orbit, nick: int = 0, code: int = 5, *, invert_monitor: bool = False,
          constant: bool = False) -> tuple[Trial, dict]:
    """Offer all rows. Only the purchased verdicts are passed to the learner."""
    seed = 10001+nick
    t = Trial(s, seed)
    paid = []
    for j, b in enumerate(history(nick)):
        if constant:
            b.fill(1)
        y = residual(features(b), code)
        if invert_monitor and j >= 8:
            y = -y
        b[:, len(s.shadow):] = 0
        q = Q[4+2*nick+int(j >= 8)]
        a, mask = t.offer(b, q, bodies('T' if j < 8 else 'P', nick))
        paid.append(b[mask].tolist())
        t.feedback((a[mask] == y[mask]).tolist())
    return t, receipt(t, seed, paid)


class OrbitGeometryTests(unittest.TestCase):
    def test_signed_dictionary_on_all_4096_inputs(self) -> None:
        b = np.array(list(product([-1, 1], repeat=12))).reshape(-1, 3, 4)
        x = features(b)
        self.assertEqual(x.shape, (4096, 60))
        np.testing.assert_array_equal(x.T @ x, 4096*np.eye(60))
        np.testing.assert_array_equal(np.concatenate(IDS), np.arange(60))
        for i, factors in enumerate(TERMS, 1):
            y = np.prod([b[:, slot, atom] for slot, atom in factors], axis=0)
            np.testing.assert_array_equal(residual(x, i), y)
            np.testing.assert_array_equal(residual(x, -i), -y)
        np.testing.assert_array_equal(residual(x, 0), 0)
        for invalid in (b[0], b[:, :2], b*2, np.full_like(b, np.nan, dtype=float)):
            with self.assertRaises(ValueError):
                features(invalid)

    def test_incumbent_cost_uncertainty_and_acceptance_thresholds(self) -> None:
        corr = np.full(60, 12)
        gains = np.array([[.25, .75, 1.], [.25, .75, 1.], [.5, .75, .75], [.5, .75, .75]])
        code, rows = compete([1, -5], corr, 16, gains, {0}, {0})
        self.assertEqual(code, -5)
        top = rows[1]
        self.assertEqual((top['reference'], top['train'], top['valid']), (1, 14, 14))
        self.assertEqual((top['add'], top['wake']), ([1], []))
        self.assertAlmostEqual(top['error'], np.sqrt(1/192))
        self.assertAlmostEqual(top['score'], .125-.5*np.sqrt(1/192)-.03)
        _, wake = compete([1, -5], corr, 16, gains, {0}, {0, 1})
        self.assertEqual((wake[1]['reference'], wake[1]['wake']), (0, [1]))
        self.assertAlmostEqual(wake[1]['score'], .5-.5*np.sqrt(1/48)-.01)
        self.assertEqual(compete([1, -5], corr-2, 16, gains, {0}, {0})[0], 0)
        gains[0, 2] -= .25
        self.assertEqual(compete([1, -5], corr, 16, gains, {0}, {0})[0], 0)
        for invalid in (gains[:3], gains[:, 1:], gains*np.nan):
            with self.assertRaises(ValueError):
                compete([1, -5], corr, 16, invalid, {0}, {0})


class OrbitTransactionTests(unittest.TestCase):
    def test_pre_action_snapshots_and_malformed_feedback(self) -> None:
        s = student()
        t = Trial(s, 10001)
        b = history()[0]
        with self.assertRaises(RuntimeError):
            Trial(s, 10002)
        with self.assertRaises(RuntimeError):
            t.feedback([])
        invalid = (Query(Q[4].cue, 1., 1.), Query(Q[4].cue, -1., 1.),
                   Query(Q[4].cue, 0., 0.), Query(np.zeros(12), 0., 1.))
        for bad in invalid:
            with self.assertRaises(ValueError):
                t.offer(b, bad, 'Falcon')
        for bad in (b[:15], b*0, b*2):
            with self.assertRaises(ValueError):
                t.offer(bad, Q[4], 'Falcon')
        self.assertEqual(t.prompts, [])
        q = deepcopy(Q[4])
        a, m = t.offer(b, q, 'Falcon')
        np.testing.assert_array_equal(m, np.random.default_rng(10001).permutation(16) < 2)
        np.testing.assert_array_equal(a, 1)
        rows = np.flatnonzero(m).tolist()
        expected = features(b)[m].T @ [1, -1]
        with self.assertRaises(ValueError):
            t.offer(b, q, 'Falcon')
        for bad in ([True], [True]*16, [1, 0], [np.bool_(True), False], (True, False)):
            with self.assertRaises(ValueError):
                t.feedback(bad)
            self.assertEqual((t.trace, t.paid), ([], 0))
        a[:] = -1
        b.fill(1)
        m[:] = False
        q.cue.fill(0.)
        row = t.feedback([True, False])
        self.assertEqual((row['rows'], row['hits'], row['n']), (rows, 1, 2))
        np.testing.assert_array_equal(t.evidence, expected)
        np.testing.assert_array_equal(t.prompts[0].cue, Q[4].cue)
        with self.assertRaises(RuntimeError):
            t.feedback([True, False])
        for key, text in ((Q[4], 'wrong'), (Q[5], 'Falcon')):
            with self.assertRaises(ValueError):
                t.offer(b, key, text)
        with self.assertRaises(ValueError):
            seal(s, 'cube', [])
        with self.assertRaises(ValueError):
            receipt(t, 10001, [])

    def test_locked_rejection_is_atomic_and_only_a_is_available(self) -> None:
        s = student('locked')
        t = Trial(s, 10001)
        b = history()[0]
        bad = b.copy()
        bad[1, 2, 0] = 2
        with self.assertRaises(ValueError):
            t.offer(bad, Q[4], 'Falcon')
        self.assertEqual((t.prompts, t.words), ([], []))
        _, mask = t.offer(b, Q[4], 'Falcon')
        t.feedback([True, True])
        np.testing.assert_array_equal(t.evidence[:4], b[mask, 0].sum(0))
        np.testing.assert_array_equal(t.evidence[4:], 0)

    def test_unpaid_rows_do_not_change_evidence_proposals_or_publication(self) -> None:
        t, u = (Trial(student(), 10001) for _ in range(2))
        rng = np.random.default_rng(10001)
        evidence = np.zeros(60, dtype=int)
        for j, b in enumerate(history()):
            q, text = (Q[4], 'Falcon') if j < 8 else (Q[5], 'apply Falcon')
            expected = rng.permutation(16) < (2 if j < 8 else 4)
            other = b.copy()
            other[~expected] *= -1
            x = features(b)
            before = t.proposal
            a, m = t.offer(b, q, text)
            f, g = u.offer(other, q, text)
            np.testing.assert_array_equal(m, expected)
            np.testing.assert_array_equal(g, m)
            np.testing.assert_array_equal(a[m], f[g])
            np.testing.assert_array_equal(a, np.where(residual(x, before) >= 0, 1, -1))
            verdict = (a[m] == b[m, 1, 0]).tolist()
            row = t.feedback(verdict)
            u.feedback(verdict)
            if j < 8:
                evidence += x[m].T @ b[m, 1, 0]
            np.testing.assert_array_equal(t.evidence, evidence)
            np.testing.assert_array_equal(t.evidence, u.evidence)
            self.assertEqual((row['before'], row['after']), (before, u.proposal))
            if j < 11:
                self.assertEqual(t.student.codes, [])
                self.assertEqual(t.student.stored, {0})
                self.assertIsNone(t.result)
        self.assertEqual(t.result, u.result)
        self.assertEqual(t.result['code'], 5)
        with self.assertRaises(ValueError):
            t.offer(b, q, text)

    def test_frozen_proposals_and_no_gain_leave_deployed_state_untouched(self) -> None:
        s = student()
        teach(s)
        snapshot = deepcopy(s)
        for kwargs in ({'invert_monitor': True}, {'constant': True}):
            t, _ = teach(s, 1, 1, **kwargs)
            self.assertEqual((t.result['action'], t.result['step'], t.result['code']),
                             ('freeze', 0., 0))
            self.assertTrue(all(row['before'] == row['after'] for row in t.trace[8:]))
            self.assertEqual(t.result['candidates'][0]['train'], 16)
            self.assertEqual(t.result['candidates'][0]['valid'], 16 if 'constant' in kwargs else 0)
            for field in ('w', 'c', 'usage'):
                np.testing.assert_array_equal(getattr(s, field), getattr(snapshot, field))
            for field in ('codes', 'aliases', 'stored', 'awake', 'folded'):
                self.assertEqual(getattr(s, field), getattr(snapshot, field))
            self.assertFalse(s.busy)
        self.assertEqual(sum(row['paid'] for row in s.ledger), 96)

    def test_adaptive_budget_includes_all_unsuppressed_monitor_verdicts(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                s = student(mode)
                t, r = teach(s)
                self.assertEqual(s.shadow, (0,) if mode == 'locked' else (0, 1, 2))
                self.assertEqual(s.folded, mode == 'compact')
                teaching = 12 if mode == 'active' else 16
                expected = [2]*(teaching//2)+[0]*(8-teaching//2)+[4]*4
                self.assertEqual([len(z['correct']) for z in r['steps']], expected)
                self.assertEqual([z['n'] for z in t.trace], expected)
                self.assertEqual(t.result['teaching'], teaching)
                self.assertEqual(t.result['paid'], sum(expected))
                self.assertEqual(s.codes, [] if mode == 'locked' else [5])
                self.assertEqual(s.stored, {'locked': {0}, 'fixed': {0, 1, 2}}.get(mode, {0, 1}))
                self.assertEqual(t.result['step'] > 0, mode != 'locked')
                self.assertEqual(restore(seal(s, 'cube', [r]), s.source, 'cube').ledger, s.ledger)
                if mode in ('grow', 'plain', 'active'):
                    next_trial, _ = teach(s, 1, 1, constant=True)
                    expected_prior = [sum(a == 0 for _, a in term)/len(term) for term in TERMS]
                    np.testing.assert_array_equal(next_trial.prior, 0. if mode == 'plain' else expected_prior)
                    self.assertEqual(next_trial.result['teaching'], 16)
                    self.assertFalse(next_trial.stop)

    def test_outbound_rows_ledger_and_receipt_are_isolated(self) -> None:
        s = student()
        t = Trial(s, 10001)
        bought = []
        for j, b in enumerate(history()):
            a, m = t.offer(b, Q[4+int(j >= 8)], bodies('TP'[int(j >= 8)], 0))
            bought.append(b[m].tolist())
            row = t.feedback((a[m] == b[m, 1, 0]).tolist())
            row['rows'].clear()
            row['correct'].clear()
            row['actions'].clear()
            self.assertEqual(len(t.trace[j]['rows']), int(m.sum()))
            self.assertEqual(len(t.trace[j]['correct']), int(m.sum()))
            self.assertEqual(len(t.trace[j]['actions']), 16)
        billed = deepcopy(s.ledger)
        t.result['monitor'][0][0] = -1
        t.result['candidates'][0]['add'].append(5)
        self.assertEqual(s.ledger, billed)
        r = receipt(t, 10001, bought)
        recorded = deepcopy(r)
        bought[0][0][0][0] *= -1
        t.trace[0]['rows'].clear()
        t.trace[0]['correct'].clear()
        self.assertEqual(r, recorded)


class OrbitDeploymentTests(unittest.TestCase):
    def test_expand_sleep_wake_protects_legacy_and_new_bindings(self) -> None:
        s = student()
        rng = np.random.default_rng(9145)
        enc = Encoder(s.source.book, rng.normal(size=(2, 100, 2)))
        frame = enc.encode(rng.integers(100, size=(32, 16)), (0, 1, 2))
        old = [s.respond(frame, q, 'Falcon') for q in (Q[0], Q[10])]
        for nick, (code, action) in enumerate(((5, 'expand'), (1, 'reuse'), (-7, 'wake'))):
            previous, protected = s.w.copy(), s.c.copy()
            t, _ = teach(s, nick, code)
            self.assertEqual((t.result['action'], t.result['code']), (action, code))
            self.assertEqual(t.result['dormant'], [1] if nick == 1 else [])
            self.assertAlmostEqual(np.linalg.norm(s.w-previous), t.result['step'])
            np.testing.assert_allclose((s.w-previous) @ protected.T, 0., atol=1e-12, rtol=0)
            self.assertLess(s.check(), 1e-12)
            for q, ref in zip((Q[0], Q[10]), old):
                np.testing.assert_array_equal(s.respond(frame, q, 'Falcon'), ref)
            for q in (Q[4], Q[5], Q[9]):
                # Before Q9 is registered, it probes the held wording of Falcon.
                if q is Q[9] and nick == 2:
                    continue
                np.testing.assert_array_equal(s.respond(frame, q, bodies('H', 0)), frame.bits[:, 1, 0])
        self.assertEqual(s.codes, [5, 1, -7])
        np.testing.assert_array_equal(s.usage, [2, 0, 1, 0])
        self.assertIsNone(s.locate(Q[0], 'Falcon Orchid'))
        self.assertIsNone(s.locate(Q[0], 'unknown'))
        self.assertEqual(s.locate(Q[4], 'Orchid'), 0)
        missing = frame.bits.copy()
        missing[:, 1] = 0
        with self.assertRaises(ValueError):
            s.predict(missing, Q[4], 'Falcon')
        s.stored.remove(1)
        with self.assertRaises(ArithmeticError):
            s.check()
        s.stored.add(1)
        s.w[0, 0] += .1
        with self.assertRaises(ArithmeticError):
            s.check()

    def test_zero_parameter_step_can_still_register_a_new_wording(self) -> None:
        s = student()
        teach(s)
        old = s.w.copy()
        t = Trial(s, 10001)
        # The first binding gives 2/3 to the intercept and 1/3 to each key.
        # These two independent unit vectors already read out code 5. Simulate
        # exact zero from the solver instead of relying on BLAS roundoff.
        with patch('mqr.studies.orbit_student.orthogonal_fit', return_value=np.zeros_like(old)):
            for j, b in enumerate(history()):
                k = int(j >= 8)
                cue = .5*(Q[4].cue+Q[5].cue)+np.sqrt(.5)*Q[6+k].cue
                np.testing.assert_allclose(old @ np.r_[1., cue], np.eye(60)[4], atol=1e-14, rtol=0)
                a, m = t.offer(b, Query(cue, 0., 1.), bodies('TP'[k], 1))
                t.feedback((a[m] == b[m, 1, 0]).tolist())
        np.testing.assert_array_equal(s.w, old)
        self.assertEqual(s.codes, [5, 5])
        self.assertEqual((t.result['action'], t.result['step'], t.result['code']), ('reuse', 0., 5))

    def test_repeated_binding_and_failed_protection_roll_back(self) -> None:
        s = student()
        teach(s)
        snapshot = deepcopy(s)
        duplicate, _ = teach(s, 0, 1)
        self.assertEqual(duplicate.result['action'], 'freeze')
        with patch('mqr.studies.orbit_student.orthogonal_fit', return_value=np.ones_like(s.w)):
            failed, _ = teach(s, 2, -60)
        self.assertTrue(any(v['eligible'] for v in failed.result['candidates']))
        self.assertEqual((failed.result['action'], failed.result['code']), ('freeze', 0))
        for field in ('w', 'c', 'usage'):
            np.testing.assert_array_equal(getattr(s, field), getattr(snapshot, field))
        for field in ('codes', 'aliases', 'stored', 'awake'):
            self.assertEqual(getattr(s, field), getattr(snapshot, field))
        self.assertFalse(s.busy)
        self.assertEqual(sum(row['paid'] for row in s.ledger), 96)
        self.assertLess(s.check(), 1e-12)

    def test_compact_closure_accepts_only_identical_and_cheaper_states(self) -> None:
        s = student()
        rng = np.random.default_rng(10403)
        enc = Encoder(s.source.book, rng.normal(size=(2, 100, 2)))
        layouts = [rng.integers(100, size=(16, n)) for n in (12, 18)]
        with self.assertRaises(ValueError):
            close(s, enc, layouts)
        t, r = teach(s, 2, -60)
        self.assertEqual(t.result['code'], -60)
        self.assertEqual(s.stored, {0, 1, 2})
        wrong_encoder = Encoder(deepcopy(s.source.book), enc.event)
        with self.assertRaises(ValueError):
            close(s, wrong_encoder, layouts)
        self.assertFalse(s.folded)
        original = enc.encode

        def altered(moves: np.ndarray, slots: tuple, compact: bool) -> Frame:
            f = original(moves, slots, compact)
            if compact:
                f.bits[0, 2, 3] *= -1
                f.base[1, 0, 0] += .01
            return f

        def expensive(moves: np.ndarray, slots: tuple, compact: bool) -> Frame:
            return replace(original(moves, slots, compact), state_bytes=96)

        with patch.object(enc, 'encode', side_effect=altered):
            self.assertEqual(close(s, enc, layouts)['changed'], 4)
            self.assertFalse(s.folded)
        with patch.object(enc, 'encode', side_effect=expensive):
            self.assertFalse(close(s, enc, layouts)['folded'])
        self.assertFalse(s.folded)
        result = close(s, enc, layouts)
        self.assertEqual(result, dict(rows=32, changed=0, folded=True, before=96, after=34, peak=37))
        with self.assertRaises(ValueError):
            close(s, enc, layouts)
        with self.assertRaises(ValueError):
            seal(s, 'cube', [r])
        witness = [x.tolist() for x in layouts]
        blob = seal(s, 'cube', [r], witness)
        for wrong in (None, wrong_encoder):
            with self.assertRaises(ValueError):
                restore(blob, s.source, 'cube', wrong)
        replica = restore(blob, s.source, 'cube', enc)
        self.assertTrue(replica.folded)
        self.assertEqual(replica.ledger, s.ledger)
        np.testing.assert_array_equal(replica.w, s.w)
        np.testing.assert_array_equal(replica.c, s.c)
        self.assertEqual(seal(replica, 'cube', [r], witness), blob)

    def test_wrong_predecessor_damaged_payload_and_inconsistent_receipts(self) -> None:
        s = student()
        _, r = teach(s)
        _, rejected = teach(s, 1, 1, invert_monitor=True)
        with self.assertRaises(ValueError):
            seal(s, 'cube', [r])
        blob = seal(s, 'cube', [r, rejected])
        other = restore(blob, s.source, 'cube')
        self.assertEqual(other.ledger, s.ledger)
        self.assertEqual([v['action'] for v in other.ledger], ['expand', 'freeze'])
        self.assertEqual(sum(v['paid'] for v in other.ledger), 64)
        with self.assertRaises(ValueError):
            restore(blob, s.source, 'different')
        for corrupted in (b'', blob[:-1], blob[:35]+bytes([blob[35] ^ 1])+blob[36:]):
            with self.assertRaises(ValueError):
                restore(corrupted, s.source, 'cube')
        for key in ('actions', 'paid', 'correct'):
            bad = deepcopy(r)
            x = bad['steps'][0][key]
            if key == 'actions':
                x[0] *= -1
            elif key == 'paid':
                x.reverse()
            else:
                x.pop()
            with self.assertRaises(ValueError):
                restore(seal(s, 'cube', [bad, rejected]), s.source, 'cube')


if __name__ == '__main__':
    unittest.main()

