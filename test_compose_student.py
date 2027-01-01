"""Offline E7 learner tests on an exhaustive four-bit synthetic observation cube."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.compose_student import (
    Student, boolean_basis, evaluate_tables, null_update, separating_rows, sign,
)
from mqr.studies.relay_student import Query, design, phase_states


BITS = np.array(list(product((-1, 1), repeat=4)))
STATES = {k: BITS.astype(float).reshape(16, 2, 2) for k in (0, 2, 4, 6, 8)}
X = design(STATES[4])
QUERIES = tuple(Query(q, 0., 1.) for q in np.eye(12))
SAME = BITS[:, 0]*BITS[:, 1]


def window(student: Student, q: Query, truth: np.ndarray) -> np.ndarray:
    """Commit the student prediction and give only the answers actually requested."""
    action = student.predict(STATES, q)
    mask = student.request(STATES)
    student.observe(STATES, q, np.where(mask, truth, 0), action)
    return mask


def trained() -> Student:
    """Teach all four independent bits, including 64 paid outcomes for gate search."""
    student = Student(width=2, seed=7248)
    for i in range(4):
        student.begin()
        for _ in range(4 if i == 0 else 2):
            window(student, QUERIES[i], BITS[:, i])
        result = student.publish()
        if result['operation'] != 'linear':
            raise AssertionError('Linear fixture failed')
    return student


class ComposeGeometryTests(unittest.TestCase):
    def test_open_then_closed_orthogonal_phase(self) -> None:
        rng = np.random.default_rng(7201)
        writes = rng.normal(size=(5, 31, 3))
        rotation = np.array([[0., 1.], [-1., 0.]])
        hidden = np.zeros((5, 2, 3))
        for t in range(1, writes.shape[1]+1):
            hidden = rotation @ hidden
            if t <= 4:
                hidden[:, 1] += writes[:, t-1]
            if t == 4:
                norms = np.linalg.norm(hidden, axis=(1, 2))
            if t > 4:
                np.testing.assert_allclose(np.linalg.norm(hidden, axis=(1, 2)), norms,
                                           atol=1e-14, rtol=0)
            frame = np.linalg.matrix_power(rotation.T, t) @ hidden
            np.testing.assert_allclose(phase_states(writes[:, :t], (4,))[4], frame,
                                       atol=1e-14, rtol=0)

    def test_minimum_parameter_step_and_old_functions(self) -> None:
        rng = np.random.default_rng(7202)
        m = Student(2)
        w = rng.normal(size=(9, 1))
        for n in range(8):
            c = m.contexts(n+1)
            old = w @ m.contexts(n).T
            target = rng.normal(size=len(w))
            result, norm = null_update(w, c, target)
            start = np.column_stack((w, np.zeros(len(w))))
            expected = np.column_stack((old, target))
            step = result-start
            np.testing.assert_allclose(result @ c.T, expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(step @ c[:-1].T, 0., atol=1e-12, rtol=0)
            reference = (expected-start @ c.T) @ np.linalg.pinv(c.T)
            np.testing.assert_allclose(step, reference, atol=1e-12, rtol=0)
            self.assertAlmostEqual(norm, np.linalg.norm(step), places=13)
            w = result
        with self.assertRaises(ValueError):
            null_update(np.zeros((9, 2)), np.array([[0., 1., 0.], [0., 1., 0.]]),
                        np.ones(9))

    def test_transient_gate_requires_full_settlement(self) -> None:
        m = Student(2)
        m.begin()
        q = QUERIES[0]
        action = m.predict(STATES, q)
        with self.assertRaises(ValueError):
            m.observe(STATES, q, BITS[:, 0]*(np.arange(16) < 8), action)
        self.assertEqual((m.paid, m.search.seen), (0, 0))
        for _ in range(3):
            self.assertTrue(window(m, q, BITS[:, 0]).all())
        with self.assertRaises(RuntimeError):
            m.publish()
        self.assertEqual((m.search.seen, m.keys), (48, []))
        window(m, q, BITS[:, 0])
        self.assertFalse(m.search.probes)
        self.assertEqual(m.publish()['operation'], 'linear')


class ComposeTablesTests(unittest.TestCase):
    def test_all_boolean_programs_no_aliases(self) -> None:
        self.assertEqual(boolean_basis(1).shape, (0, 3))
        for n in range(2, 7):
            cube = np.array(list(product((-1, 1), repeat=n)))
            tables = boolean_basis(n)
            actual = evaluate_tables(cube, tables)
            self.assertEqual(len(tables), 2+2*n+5*n*(n-1))
            self.assertEqual(len(np.unique(actual.T, axis=0)), len(tables))
        table = np.array([[0, 1, code] for code in (9, 6, 8, 14)])
        expected = np.column_stack((SAME, -SAME, BITS[:, :2].min(1), BITS[:, :2].max(1)))
        np.testing.assert_array_equal(evaluate_tables(BITS, table), expected)

    def test_query_greedily_separates_distinguishable_votes(self) -> None:
        votes = evaluate_tables(BITS, boolean_basis(4))
        for observed in (votes, votes[:, :1], np.vstack([votes[:3]]*3)):
            selected = separating_rows(observed)
            self.assertEqual(len(selected), len(set(selected)))
            ties = np.ones((observed.shape[1], observed.shape[1]), dtype=bool)
            for idx in selected:
                gain = [np.sum(ties & (row[:, None] != row)) for row in observed]
                self.assertGreater(gain[idx], 0)
                self.assertEqual(gain[idx], max(gain))
                ties &= observed[idx, :, None] == observed[idx]
            np.testing.assert_array_equal(ties, np.all(observed[:, :, None] == observed[:, None, :],
                                                       axis=0))

    def test_unverified_program_freezes_and_verified_publishes(self) -> None:
        m = trained()
        old = m.columns()
        q = QUERIES[4]
        m.begin()
        paid = window(m, q, SAME)
        self.assertTrue(paid[separating_rows(evaluate_tables(BITS, boolean_basis(4)))].all())
        self.assertLess(int(paid.sum()), 16)
        frozen = m.publish()
        self.assertEqual((frozen['operation'], frozen['pretest']), ('freeze', 0))
        self.assertFalse(m.retrieve(q)[1])
        self.assertFalse(m.verified)
        np.testing.assert_array_equal(m.columns(), old)
        m.begin()
        first = window(m, q, SAME)
        follow = window(m, q, SAME)
        report = m.publish()
        self.assertEqual(report['rule'], (0, 1, 9))
        self.assertEqual(report['operation'], 'table')
        self.assertEqual(report['pretest'], int(follow.sum()))
        self.assertEqual(report['hits'], report['pretest'])
        self.assertEqual(report['labels'], int(first.sum()+follow.sum()))
        np.testing.assert_array_equal(sign(m.score(X, q)), SAME)
        np.testing.assert_allclose(m.columns()[:, :4], old, atol=1e-12, rtol=0)
        self.assertGreaterEqual(m.check(), -1e-10)

    def test_only_verified_other_pairs_reduce_initial_confirmation(self) -> None:
        m = trained()
        q = QUERIES[5]
        m.begin()
        window(m, q, SAME)
        m.verified = {9: [(0, 1, 12)]}
        self.assertEqual(m.request(STATES).sum(), 16)
        m.verified[9].append((2, 3, 12))
        self.assertLess(m.request(STATES).sum(), 16)
        m.credit = False
        self.assertEqual(m.request(STATES).sum(), 16)


class ComposeTransactionTests(unittest.TestCase):
    def test_primary_feedback_ignores_unpaid_rows(self) -> None:
        m = trained()
        m.begin()
        other = deepcopy(m)
        q = QUERIES[4]
        mask = m.request(STATES)
        y = np.where(mask, SAME, 0)
        changed = deepcopy(STATES)
        for state in changed.values():
            state[~mask] *= -1
        for model, states in ((m, STATES), (other, changed)):
            before = model.paid
            action = model.predict(states, q)
            with self.assertRaises(ValueError):
                model.observe(states, q, y, -action)
            self.assertEqual(model.paid, before)
            model.observe(states, q, y, action)
            self.assertEqual(model.paid-before, mask.sum())
            _, bank, paid = model.work['bank'][0]
            np.testing.assert_array_equal(paid, SAME[mask])
            np.testing.assert_array_equal(bank[model.search.selected], STATES[4][mask])
        for key in ('linear', 'dense', 'errors', 'gram', 'rhs'):
            np.testing.assert_array_equal(m.work[key], other.work[key])
        self.assertEqual(m.work['shadow'], other.work['shadow'])

    def test_new_evidence_can_revise_a_tentative_program(self) -> None:
        m = trained()
        q = QUERIES[5]
        m.begin()
        window(m, q, SAME)
        self.assertEqual(m.work['shadow'].program, (0, 1, 9))
        self.assertFalse(m.retrieve(q)[1])
        window(m, q, -SAME)
        self.assertNotEqual(m.work['shadow'].program, (0, 1, 9))
        self.assertFalse(m.retrieve(q)[1])
        self.assertFalse(m.verified)

    def test_old_exact_wording_cannot_be_overwritten(self) -> None:
        m = trained()
        initial = m.columns()
        original = m.score(X, QUERIES[0])
        m.begin()
        for _ in range(2):
            window(m, QUERIES[0], BITS[:, 1])
        self.assertEqual(m.publish()['operation'], 'freeze')
        self.assertEqual(m.retrieve(QUERIES[0]), (0, True))
        np.testing.assert_array_equal(m.columns(), initial)
        np.testing.assert_array_equal(m.score(X, QUERIES[0]), original)
        self.assertIsNone(m.work)

    def test_failed_floor_reverts_binding_and_parameters(self) -> None:
        m = trained()
        initial = m.w.copy()
        q = QUERIES[6]
        m.begin()
        for _ in range(2):
            window(m, q, SAME)
        with patch.object(m, 'check', return_value=-.2):
            with self.assertRaises(ArithmeticError):
                m.publish()
        np.testing.assert_array_equal(m.w, initial)
        self.assertEqual((len(m.keys), len(m.rules), len(m.atoms)), (4, 4, 4))
        self.assertFalse(m.retrieve(q)[1])
        self.assertFalse(m.verified)
        self.assertGreaterEqual(m.check(), -1e-10)

    def test_auxiliary_query_needs_paid_evidence(self) -> None:
        m = trained()
        q = QUERIES[7]
        before = m.w.copy()
        m.confirm(STATES[4], q, np.zeros(16, dtype=int))
        self.assertEqual(m.follow_paid, 0)
        self.assertFalse(m.retrieve(q)[1])
        for half in range(2):
            paid = np.where(np.arange(16) % 2 == half, BITS[:, 0], 0)
            m.confirm(STATES[4], q, paid)
            self.assertEqual(m.follow_paid, 8*(half+1))
            if half == 0:
                self.assertFalse(m.retrieve(q)[1])
        self.assertEqual(m.retrieve(q), (0, True))
        np.testing.assert_array_equal(m.w, before)

    def test_wrong_auxiliary_binding_can_be_corrected_in_place(self) -> None:
        m = trained()
        q = QUERIES[8]
        before = m.w.copy()
        m.confirm(STATES[4], q, BITS[:, 0])
        self.assertEqual(m.retrieve(q), (0, True))
        np.testing.assert_array_equal(sign(m.score(X, q)), BITS[:, 0])
        key_count, log_length = len(m.keys), len(m.log)
        # Two rounds of eight purchased rows, all contradicting the first mapping.
        ids = np.flatnonzero(BITS[:, 0] != BITS[:, 1])
        for i in range(2):
            m.confirm(STATES[4][ids], q, BITS[ids, 1])
            self.assertEqual(m.follow_paid, 16+8*(i+1))
            if not i:
                self.assertEqual(m.retrieve(q), (0, True))
        self.assertEqual(m.retrieve(q), (1, True))
        np.testing.assert_array_equal(sign(m.score(X, q)), BITS[:, 1])
        self.assertEqual(len(m.keys), key_count)
        self.assertGreater(len(m.log), log_length)
        self.assertEqual(m.log[-1]['action'], 'rebound')
        self.assertEqual((m.log[-1]['n'], m.log[-1]['hits']), (16, 16))
        self.assertGreaterEqual(m.check(), -1e-10)
        np.testing.assert_array_equal(m.w, before)

    def test_auxiliary_corrections_cannot_reassign_a_published_primary(self) -> None:
        m = trained()
        initial = m.score(X, QUERIES[0])
        keys = m.binding.copy()
        anchors = len(m.anchors)
        for _ in range(4):
            m.confirm(STATES[4], QUERIES[0], BITS[:, 1])
        self.assertEqual(m.follow_paid, 64)
        self.assertEqual(m.retrieve(QUERIES[0]), (0, True))
        self.assertEqual(m.binding, keys)
        self.assertEqual(len(m.anchors), anchors)
        np.testing.assert_array_equal(m.score(X, QUERIES[0]), initial)
        self.assertEqual(m.log[-1]['action'], 'protected')
        self.assertGreaterEqual(m.check(), -1e-10)

    def test_malformed_auxiliary_feedback_cannot_be_billed(self) -> None:
        m = trained()
        for y in (BITS[:15, 0], BITS[:, :1], np.full(16, 2), np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                m.confirm(STATES[4], QUERIES[8], y)
            self.assertEqual(m.follow_paid, 0)
            self.assertFalse(m.pending)

    def test_ambiguous_or_insufficient_evidence_cannot_switch_a_binding(self) -> None:
        m = trained()
        q = QUERIES[8]
        m.confirm(STATES[4], q, BITS[:, 0])
        # Exactly 14 correct votes for one candidate, 12 for another. The gap
        # is 2/16, which must be exceeded before committing a different slot.
        equal = np.flatnonzero(BITS[:, 0] == BITS[:, 1])
        other = np.flatnonzero(BITS[:, 0] != BITS[:, 1])
        idx = np.concatenate((equal, equal[:2], other[:6]))
        target = BITS[idx, 1].copy()
        target[-2:] *= -1
        self.assertEqual((np.sum(BITS[idx, 0] == target), np.sum(BITS[idx, 1] == target)),
                         (12, 14))
        m.confirm(STATES[4][idx], q, target)
        self.assertEqual(m.retrieve(q), (0, True))
        self.assertTrue(m.pending)


if __name__ == '__main__':
    unittest.main()
