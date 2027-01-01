"""Offline E9 numerical and transaction tests using the synthetic four-atom cube."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

from mqr.studies.factor_student import Book, Lesson as FactorLesson
from mqr.studies.weave_checkpoint import dump, load
from mqr.studies.weave_student import (
    Lesson, Memory, MODES, RIDGE, choose, discretize, geometry, solve,
)
from test_compose_student import BITS, QUERIES as Q, STATES, trained

STATE = STATES[4]
CELLS = np.arange(16)
TARGET = BITS[:, 0]*BITS[:, 1]


def memory(mode: str = 'fixed', paired: bool = False) -> Memory:
    """Pair every synthetic coordinate with its XOR-3 partner via old sign votes."""
    m = Memory(Book(trained()), mode, seed=9211)
    if paired:
        for i in CELLS:
            if i < (i ^ 3):
                pair = [i, i ^ 3]
                m.same[np.ix_(pair, pair)] = 16
    return m


def settle(trial: Lesson, target: np.ndarray, query, cells: np.ndarray = CELLS) -> dict:
    """Pay only the requested rows in their original order."""
    margin, mask = trial.action(cells, query)
    return trial.feedback(((margin[mask] >= 0) == (target[cells[mask]] > 0)).tolist())


class WeaveMetricTests(unittest.TestCase):
    def test_atom_order_and_evidence_coordinates(self) -> None:
        m = memory()
        order = [2, 0, 3, 1]
        m.book.base.atoms = order
        expected = (BITS[:, order] > 0).astype(int) @ [8, 4, 2, 1]
        np.testing.assert_array_equal(m.indices(STATE), expected)
        trial = Lesson(m)
        rng = np.random.default_rng(9117)
        labels = np.empty(16, dtype=int)
        labels[expected] = TARGET
        for j in range(6):
            cells = m.indices(STATE[rng.permutation(16)])
            settle(trial, labels, Q[4+int(j == 5)], cells)
        votes = np.outer(labels, labels)
        np.testing.assert_array_equal(m.same, votes > 0)
        np.testing.assert_array_equal(m.different, votes < 0)
        np.testing.assert_array_equal(m.score(STATE, Q[4]), TARGET)

    def test_positive_definite_geometry_and_coordinate_ablation(self) -> None:
        m = memory(paired=True)
        same, different = m.same.copy(), m.different.copy()
        rng = np.random.default_rng(9118)
        for v in rng.integers(-1, 2, size=(5, 16)):
            products = np.outer(v, v)
            same += products > 0
            different += products < 0
        fixed, edges = geometry(same, different, 'fixed', m.perm)
        np.testing.assert_array_equal(edges > 0, (CELLS[:, None] ^ CELLS) == 3)
        for mode in MODES:
            p, _ = geometry(same, different, mode, m.perm)
            np.testing.assert_allclose(p, p.T, rtol=0, atol=1e-14)
            np.testing.assert_allclose(np.diag(p), 1., rtol=0, atol=1e-14)
            self.assertGreater(np.linalg.eigvalsh(p).min(), 0)
            if mode == 'shuffle':
                np.testing.assert_allclose(p, fixed[np.ix_(m.perm, m.perm)])
                np.testing.assert_allclose(np.linalg.eigvalsh(p), np.linalg.eigvalsh(fixed))
            if mode == 'moment':
                raw = np.eye(16)+same-different
                np.testing.assert_allclose(p, raw/np.sqrt(np.outer(raw.diagonal(), raw.diagonal())))
        self.assertFalse(geometry(np.full((16, 16), 4), m.different, 'fixed', m.perm)[1].any())

    def test_ridge_is_the_direct_regularized_solution(self) -> None:
        m = memory(paired=True)
        p = Lesson(m).m
        ids = np.array([0, 0, 1, 1, 1, 3, 7, 8, 8, 9, 13])
        y = np.array([1, -1, -1, -1, 1, 1, -1, 1, 1, -1, -1])
        x = np.eye(16)[ids]
        v, cov = solve(p, x.sum(0), x.T @ y)
        gram = x.T @ x + RIDGE*np.linalg.inv(p)
        np.testing.assert_allclose(v, np.linalg.solve(gram, x.T @ y), atol=1e-12, rtol=0)
        np.testing.assert_allclose(cov, RIDGE*np.linalg.inv(gram), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(discretize(np.array([-.1, -.09, 0., .09, .1])),
                                      [-1, 0, 0, 0, 1])

    def test_same_purchased_rows_generalize_only_to_supported_partners(self) -> None:
        trials = [Lesson(memory(mode, paired=True)) for mode in ('fixed', 'identity', 'shuffle')]
        for _ in range(2):
            rows = [settle(trial, TARGET, Q[4]) for trial in trials]
            self.assertTrue(all(r['y'] == rows[0]['y'] for r in rows))
        learned, independent, shuffled = trials
        bought = learned.counts > 0
        supported = bought | bought[CELLS ^ 3]
        self.assertEqual(bought.sum(), 8)
        self.assertGreater(supported.sum(), 8)
        np.testing.assert_array_equal(discretize(learned.value), TARGET*supported)
        np.testing.assert_array_equal(discretize(independent.value), TARGET*bought)
        self.assertTrue(np.any(discretize(shuffled.value) != TARGET*supported))
        for trial in trials:
            self.assertEqual(trial.student.paid, 8)
            np.testing.assert_array_equal(trial.votes, TARGET*bought)


class WeaveLessonTests(unittest.TestCase):
    def test_commitment_survives_invalid_rewards_and_caller_edits(self) -> None:
        trial = Lesson(memory())
        cells = CELLS.copy()
        margin, mask = trial.action(cells, Q[4])
        before = deepcopy(trial)
        mask[:] = False
        margin[:] = -1
        cells[:] = 3
        for bad in ([], [True]*5, (True,)*4, [1]*4, [None]*4):
            with self.assertRaises(ValueError):
                trial.feedback(bad)
            self.assertEqual(trial.student.paid, 0)
            self.assertIsNotNone(trial.pending)
        with self.assertRaises(RuntimeError):
            trial.action(CELLS, Q[4])
        reward = [True, False, False, True]
        receipt = trial.feedback(reward)
        expected = before.feedback(reward)
        self.assertEqual(receipt, expected)
        for key in ('pred', 'y', 'a'):
            receipt[key][0] = 77
        self.assertEqual(trial.rows[0], expected)
        self.assertEqual(trial.student.paid, 4)
        with self.assertRaises(RuntimeError):
            trial.feedback(reward)
        with self.assertRaises(ValueError):
            trial.action(CELLS, Q[5])

    def test_unobserved_cells_and_tied_votes_cannot_create_evidence(self) -> None:
        trial = Lesson(memory('active'))
        alias = np.full(16, 5)
        self.assertEqual(choose(alias, np.eye(16), CELLS, True).sum(), 1)
        for j in range(6):
            row = settle(trial, TARGET, Q[4+int(j == 5)], alias)
            self.assertEqual(row['n'], (1, 0, 0, 0, 8, 8)[j])
        self.assertEqual(trial.student.paid, 17)
        np.testing.assert_array_equal(np.argwhere(trial.student.same), [[5, 5]])
        self.assertFalse(trial.student.different.any())
        other = Lesson(memory())
        for j in range(6):
            settle(other, TARGET if j < 5 else -TARGET, Q[4+int(j == 5)])
        tied = other.votes == 0
        self.assertTrue(tied.any())
        self.assertFalse(other.student.same[tied].any() or other.student.different[tied].any())

    def test_validation_isolation_accept_reject_and_training_error_gate(self) -> None:
        original = Lesson(memory())
        for _ in range(4):
            settle(original, TARGET, Q[4])
        noisy = deepcopy(original)
        settle(noisy, -TARGET, Q[4])
        noisy.action(CELLS, Q[5])
        noisy.feedback([True]*8)
        self.assertEqual((noisy.result['errors'], noisy.result['hits'], noisy.result['action']),
                         (8, 8, 'freeze'))
        settle(original, TARGET, Q[4])
        for hits in (6, 7):
            lesson = deepcopy(original)
            lesson.action(CELLS, Q[5])
            row = lesson.feedback([True]*hits+[False]*(8-hits))
            self.assertEqual(row['step'], 0.)
            np.testing.assert_array_equal(lesson.value, original.value)
            np.testing.assert_array_equal(lesson.cov, original.cov)
            np.testing.assert_array_equal(lesson.result['table'], TARGET)
            self.assertEqual(lesson.result['action'], 'freeze' if hits == 6 else 'add')
            self.assertEqual(lesson.student.paid, 32)
            self.assertEqual(lesson.student.cost()['programs'], int(hits == 7))
            self.assertTrue(lesson.student.same.any())
            saved = deepcopy(lesson.student.receipts)
            lesson.result['witness'][0] = lesson.result['table'][0] = 77
            self.assertEqual(lesson.student.receipts, saved)

    def test_watch_cancels_misleading_geometry_before_publication(self) -> None:
        trial = Lesson(memory('watch', paired=True))
        for j in range(6):
            row = settle(trial, BITS[:, 3], Q[4+int(j == 5)])
            if j == 4:
                self.assertGreaterEqual(row['clashes'], 2)
                self.assertTrue(row['reset'])
                expected = solve(np.eye(16), trial.counts, trial.votes)[0]
                np.testing.assert_allclose(trial.value, expected, atol=1e-12)
        signs = np.sign(trial.votes)
        np.testing.assert_array_equal(trial.student.same, np.outer(signs, signs) > 0)
        np.testing.assert_array_equal(trial.student.different, np.outer(signs, signs) < 0)


class WeavePublicationTests(unittest.TestCase):
    def test_protected_book_and_minimum_orthogonal_update(self) -> None:
        m = memory()
        old = FactorLesson(m.book, 9137)
        for j in range(4):
            margin, mask = old.action(STATE, Q[4+int(j == 3)])
            old.feedback(((margin[mask] >= 0) == (TARGET[mask] > 0)).tolist())
        self.assertEqual(old.result['action'], 'add')
        previous = [m.score(STATE, q) for q in Q[:6]]
        for pair in (Q[:2], Q[4:6], (Q[6], Q[6])):
            self.assertEqual(m.register(pair, -TARGET), ('freeze', 0.))
        self.assertEqual(m.register(Q[6:8], TARGET)[0], 'add')
        old_w, old_c = m.w.copy(), m.c.copy()
        op, norm = m.register(Q[8:10], -TARGET)
        self.assertEqual(op, 'add')
        step = m.w-old_w
        reference = np.linalg.pinv(m.c) @ (m.y-m.c @ old_w.T)
        np.testing.assert_allclose(step.T, reference, atol=1e-12, rtol=0)
        np.testing.assert_allclose(step @ old_c.T, 0., atol=1e-12, rtol=0)
        self.assertAlmostEqual(norm, np.linalg.norm(step))
        for q, score in zip(Q[:6], previous):
            np.testing.assert_array_equal(m.score(STATE, q), score)
        np.testing.assert_array_equal(m.score(STATE, Q[6]), TARGET)
        self.assertEqual(m.register(Q[6:8], -TARGET), ('freeze', 0.))

    def test_checkpoint_replays_add_freeze_next_request_and_payment(self) -> None:
        m = memory()
        for i in range(2):
            trial = Lesson(m)
            for j in range(6):
                settle(trial, -TARGET if i and j == 5 else TARGET, Q[4+2*i+int(j == 5)])
                if j == 0:
                    with self.assertRaises((ValueError, RuntimeError)):
                        dump(m, 'cube')
        self.assertEqual([r['action'] for r in m.receipts], ['add', 'freeze'])
        payload = dump(m, 'cube')
        restored = load(payload, 'cube')
        self.assertEqual(restored.paid, 64)
        self.assertEqual(restored.receipts, m.receipts)
        self.assertEqual(restored.cost(), m.cost())
        for key in ('w', 'c', 'y', 'same', 'different', 'perm'):
            np.testing.assert_array_equal(getattr(restored, key), getattr(m, key))
        self.assertEqual(settle(Lesson(m), TARGET, Q[8]), settle(Lesson(restored), TARGET, Q[8]))
        for invalid, version in ((payload[:-1], 'cube'), (payload, 'wrong')):
            with self.assertRaises(ValueError):
                load(invalid, version)
        for field in ('same', 'w', 'paid'):
            broken = load(payload, 'cube')
            if field == 'paid':
                broken.paid += 1
            else:
                getattr(broken, field)[0, -1] += 1
            with self.assertRaises((ValueError, RuntimeError)):
                dump(broken, 'cube')


if __name__ == '__main__':
    unittest.main()
