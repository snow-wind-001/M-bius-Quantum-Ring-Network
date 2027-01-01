"""Offline E8 certificates and transactional behavior on a perfect four-bit cube."""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.factor_checkpoint import dump, load
from mqr.studies.factor_student import Book, Lesson, MODES, first_request, orthogonal_fit
from mqr.studies.relay_student import Query
from test_compose_student import BITS, QUERIES as Q, STATES, trained

STATE = STATES[4]


def oracle(book: Book) -> np.ndarray:
    """Independent signed truth vectors [16,70] in the book's declared order."""
    return np.array([[2*((code >> (2*int(x[i] > 0)+int(x[j] > 0))) & 1)-1
                      for i, j, code in book.p] for x in BITS])


class FactorBookTests(unittest.TestCase):
    def test_orthogonal_projection_matches_global_minimum(self) -> None:
        rng = np.random.default_rng(8123)
        w, c, x, y = [rng.normal(size=s) for s in ((7, 12), (5, 12), (2, 12), (2, 7))]
        step = orthogonal_fit(w, c, x, y)
        rhs = np.vstack((np.zeros((5, 7)), y-x @ w.T))
        reference = np.linalg.pinv(np.vstack((c, x))) @ rhs
        np.testing.assert_allclose(step.T, reference, rtol=0, atol=1e-12)
        np.testing.assert_allclose(step @ c.T, 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose((w+step) @ x.T, y.T, rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            orthogonal_fit(w, c, c[:2], y)

    def test_publication_protection_capacity_and_rollback(self) -> None:
        b = Book(trained(), capacity=3)
        original = b.score(STATE, Q[0])
        self.assertEqual(b.register(Q[:2], 9), ('protected', 0.))
        self.assertEqual(b.register(Q[4:6], 9)[0], 'add')
        fixed = b.score(STATE, Q[4])
        keep = tuple(a.copy() for a in (b.w, b.c, b.ids))
        self.assertEqual(b.register(Q[4:6], 9), ('reuse', 0.))
        self.assertEqual(b.register(Q[4:6], 6), ('protected', 0.))
        self.assertEqual(b.register(Q[5:7], 9), ('duplicate', 0.))
        self.assertEqual(b.register((Q[6], Q[6]), 9), ('duplicate', 0.))
        with patch.object(b, 'check', side_effect=ArithmeticError):
            with self.assertRaises(ArithmeticError):
                b.register(Q[6:8], 6)
        for actual, expected in zip((b.w, b.c, b.ids), keep):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(b.register(Q[6:8], 6)[0], 'add')
        self.assertEqual(b.register(Q[8:10], 9)[0], 'bind')
        self.assertEqual(b.register(Q[10:12], 8), ('capacity', 0.))
        self.assertLess(b.check(), 1e-12)
        np.testing.assert_array_equal(b.score(STATE, Q[0]), original)
        np.testing.assert_array_equal(b.score(STATE, Q[4]), fixed)
        self.assertEqual((b.cost()['keys'], b.cost()['programs']), (6, 2))

    def test_invalid_publication_or_scoring_rejects_without_mutation(self) -> None:
        b = Book(trained())
        for index in (-1, 70, True, 4.0):
            with self.assertRaises(ValueError):
                b.register(Q[4:6], index)
        for queries in (Q[4:5], Q[4:7]):
            with self.assertRaises(ValueError):
                b.register(queries, 9)
        for bad in (Query(Q[0].cue, np.nan, 1.), Query(Q[4].cue, 0., 0.),
                    Query(2*Q[4].cue, 0., 1.), Query(np.ones(1), 0., 1.)):
            with self.assertRaises(ValueError):
                b.register((Q[5], bad), 9)
            with self.assertRaises(ValueError):
                b.score(STATE, bad)
        self.assertEqual((len(b.c), len(b.ids), b.paid), (0, 0, 0))
        self.assertFalse(b.w.any())

    def test_prior_controls_leave_registered_keys_unchanged(self) -> None:
        query = Query((3*Q[4].cue+4*Q[8].cue)/5, .1, 1.)
        for mode in MODES:
            b = Book(trained(), mode)
            self.assertIsNone(b.prior(query)[1])
            b.register(Q[4:6], 9)
            b.register(Q[6:8], 6)
            known, selected = b.prior(Q[4])
            self.assertEqual((selected, known.argmax()), (9, 9))
            if mode == 'factor':
                expected = np.exp(6*b.f @ b.f[9])
                np.testing.assert_allclose(known, expected/expected.sum(), atol=1e-12, rtol=0)
            else:
                np.testing.assert_array_equal(known, np.arange(70) == 9)
            mass, index = b.prior(query)
            if mode == 'flat':
                self.assertIsNone(index)
                np.testing.assert_allclose(mass, 1/70)
                continue
            mapping = np.array([6, 6, 9, 9]) if mode == 'shuffled' else b.ids
            value = np.r_[1., query.cue] @ np.linalg.pinv(b.c) @ b.f[mapping]
            if mode == 'nearest':
                value = b.f[9]
            if mode == 'frequency':
                value = b.f[b.ids].mean(0)
            expected = np.exp(6*b.f @ value)
            np.testing.assert_allclose(mass, expected/expected.sum(), atol=1e-12, rtol=0)
            self.assertEqual(index, int(mass.argmax()))
            np.testing.assert_allclose(b.score(STATE, query), oracle(b)[:, index]+.1)

    def test_first_request_optimizes_every_four_row_design(self) -> None:
        b = Book(trained())
        votes = oracle(b)
        rng = np.random.default_rng(8191)
        mass = rng.random(len(b.p))
        mass /= mass.sum()
        def quality(ids):
            signatures = votes[list(ids)].T
            _, inverse, counts = np.unique(signatures, axis=0, return_inverse=True, return_counts=True)
            return mass[counts[inverse] == 1].sum(), -int(counts @ counts)
        mask = first_request(BITS, votes, mass)
        self.assertEqual(mask.sum(), 4)
        self.assertEqual(quality(np.flatnonzero(mask)), max(map(quality, combinations(range(16), 4))))
        order = rng.permutation(16)
        np.testing.assert_array_equal(first_request(BITS[order], votes[order], mass), mask[order])
        with self.assertRaises(ValueError):
            first_request(BITS, votes, 2*mass)


class FactorLessonTests(unittest.TestCase):
    def test_restore_at_settlement_keeps_known_and_unseen_scores(self) -> None:
        book = Book(trained())
        trial = Lesson(book, 8192)
        for j in range(4):
            margin, mask = trial.action(STATE, Q[4+int(j == 3)])
            trial.feedback(((margin[mask] >= 0) == (BITS[mask, 0] == BITS[mask, 1])).tolist())
            if j == 0:
                with self.assertRaises(RuntimeError):
                    dump(book, 'synthetic')
        saved = dump(book, 'synthetic')
        restored = load(saved, 'synthetic')
        self.assertEqual(restored.receipts, book.receipts)
        self.assertEqual(restored.cost(), book.cost())
        for query in Q:
            np.testing.assert_array_equal(restored.score(STATE, query), book.score(STATE, query))
        with self.assertRaises(ValueError):
            load(saved, 'other')
        with self.assertRaises(ValueError):
            load(saved[:-1], 'synthetic')

    def test_all_seventy_functions_pay_only_masked_rows_and_validate_once(self) -> None:
        base = trained()
        library = oracle(Book(base))
        np.testing.assert_array_equal(Book(base).bits(STATE), BITS)
        self.assertEqual(np.unique(library.T, axis=0).shape[0], 70)
        for i, target in enumerate(library.T):
            with self.subTest(program=i):
                b = Book(base)
                lesson = Lesson(b, 8100+i)
                errors = np.zeros(70, dtype=int)
                paid = 0
                for j in range(4):
                    q = Q[4+int(j == 3)]
                    before = lesson.candidate
                    margin, mask = lesson.action(STATE, q)
                    expected = b.score(STATE, q) if before is None else library[:, before]
                    np.testing.assert_array_equal(margin, expected)
                    feedback = ((margin[mask] >= 0) == (target[mask] > 0)).tolist()
                    receipt = lesson.feedback(feedback)
                    np.testing.assert_array_equal(receipt['labels'], np.where(mask, target, 0))
                    self.assertEqual(receipt['hits'], sum(feedback))
                    paid += len(feedback)
                    self.assertEqual(b.paid, paid)
                    if j < 3:
                        errors += (library[mask] != target[mask, None]).sum(0)
                        self.assertEqual(lesson.candidate, int(errors.argmin()))
                        self.assertEqual(len(b.ids), 0)
                    else:
                        self.assertEqual((len(feedback), before, lesson.candidate), (8, i, i))
                    np.testing.assert_array_equal(lesson.mistakes, errors)
                self.assertEqual((lesson.result['action'], lesson.result['n']), ('add', paid))
                self.assertEqual(b.receipts, [lesson.result])
                for q in Q[4:6]:
                    np.testing.assert_array_equal(b.score(STATE, q), target)
                with self.assertRaises(ValueError):
                    lesson.action(STATE, Q[4])

    def test_bad_feedback_keeps_commitment_and_caller_mutations_are_isolated(self) -> None:
        lesson = Lesson(Book(trained()), 8213)
        with self.assertRaises(RuntimeError):
            lesson.feedback([])
        q = Query(Q[4].cue.copy(), 0., 1.)
        state = STATE.copy()
        margin, mask = lesson.action(state, q)
        saved = deepcopy(lesson)
        margin[:] = 0
        mask[:] = False
        state[:] = 0
        q.cue[:] = 0
        with self.assertRaises(ValueError):
            lesson.action(STATE, Q[4])
        for invalid in ([], [True]*5, (True,)*4, [0]*4, [np.bool_(True)]*4, [None]*4):
            with self.assertRaises(ValueError):
                lesson.feedback(invalid)
            self.assertEqual((lesson.book.paid, lesson.windows, lesson.candidate), (0, [], None))
            for a, b in zip(lesson.pending[:3], saved.pending[:3]):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(lesson.pending[3].cue, Q[4].cue)
        rewards = [True, False, True, False]
        self.assertEqual(lesson.feedback(rewards), saved.feedback(rewards))
        self.assertEqual(lesson.book.paid, 4)
        with self.assertRaises(RuntimeError):
            lesson.feedback(rewards)
        with self.assertRaises(ValueError):
            lesson.action(STATE, Q[5])
        self.assertIsNone(lesson.pending)

    def test_gates_reject_ties_training_error_and_failed_validation(self) -> None:
        for kind in ('ties', 'contradictory', 'six', 'seven'):
            with self.subTest(case=kind):
                b = Book(trained())
                lesson = Lesson(b, 8187)
                state = np.repeat(STATE[:1], 16, axis=0) if kind == 'ties' else STATE
                for j in range(3):
                    margin, mask = lesson.action(state, Q[4])
                    target = b.bits(state)[:, 0] * b.bits(state)[:, 2]
                    if kind == 'contradictory' and j == 0:
                        target = -target
                    lesson.feedback(((margin[mask] >= 0) == (target[mask] > 0)).tolist())
                mistakes, proposal = lesson.mistakes.copy(), lesson.candidate
                _, mask = lesson.action(state, Q[5])
                self.assertEqual(mask.sum(), 8)
                hits = {'six': 6, 'seven': 7}.get(kind, 8)
                lesson.feedback([True]*hits + [False]*(8-hits))
                np.testing.assert_array_equal(lesson.mistakes, mistakes)
                self.assertEqual(lesson.candidate, proposal)
                r = lesson.result
                self.assertEqual(r['ties'] > 1, kind == 'ties')
                self.assertEqual(r['errors'] > .125*lesson.n, kind == 'contradictory')
                self.assertEqual(r['action'], 'add' if kind == 'seven' else 'freeze')
                self.assertEqual(len(b.ids), 2 if kind == 'seven' else 0)


if __name__ == '__main__':
    unittest.main()
