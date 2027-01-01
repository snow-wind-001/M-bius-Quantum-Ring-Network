"""E17 prequential interaction and billing contracts. No checkpoint or network."""
from __future__ import annotations

from copy import deepcopy
import random
import unittest

import numpy as np

from experiments.keel_play import questions
from experiments.sail_play import Panel, SEEDS, play, syllabus
from mqr.go import GoBoard
from mqr.studies.keel_agent import LanguageRow, distances
from mqr.studies.sail_agent import Contest, Learner, WIDTHS, votes


def encode(text: str) -> LanguageRow:
    """A deterministic stub. The experiments use Qwen's frozen language features."""
    return LanguageRow.build(3., np.arange(32)+len(text))


class TestSail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = questions(17113)

    def teach(self, student, lag, sign, phrase='a', signal='x'):
        for row, pair, gold in self.rows:
            student.delay.rows = list(row)
            answer = student.offer(phrase, signal, pair)
            self.assertTrue(answer.buy)
            student.settle(answer.choice == (gold[lag]^sign))

    def test_bad_configuration(self):
        for k in (-1, 513):
            with self.assertRaises(ValueError):
                Learner(encode, 0, 'scheduled', quota=k)
        for mode, phase in [('other', 0), ('soft', 4), ('deep', -1)]:
            with self.assertRaises(ValueError):
                Learner(encode, phase, mode)

    def test_votes(self):
        for row, pair, gold in self.rows:
            x = votes(*distances(row, pair))
            self.assertFalse(x.flags.writeable)
            for z, w in enumerate(WIDTHS):
                np.testing.assert_array_equal(x[z, :w, 0], gold[:w])
                np.testing.assert_array_equal(x[z, :w, 1], 1-np.array(gold[:w]))
                np.testing.assert_array_equal(x[z, w:], .5)
        self.assertTrue(np.all(votes(0, 65535) == .5))

    def test_missing_history(self):
        a = Learner(encode, 0)
        start = a.prior(('a', 'x'))
        self.assertTrue(a.offer('a', 'x', (0, 1)).buy)
        a.settle(False)
        np.testing.assert_allclose(a.recent['a', 'x'], start, atol=1e-14)
        self.assertFalse(a.sealed)

    def test_pending_receipt(self):
        a = Learner(encode, 1, 'every')
        for text, signal in [(' ', 'x'), ('a', '')]:
            with self.assertRaises(ValueError):
                a.offer(text, signal, (0, 1))
        a.offer('a', 'x', (2, 3))
        for op in (a.clear_board, lambda: a.offer('b', 'x', (2, 3)),
                   lambda: a.settle(None), lambda: a.settle(1)):
            with self.assertRaises(ValueError):
                op()
        self.assertEqual((a.paid, a.moves), (0, 0))
        a.decline()
        self.assertEqual((a.paid, a.moves), (0, 1))
        self.assertFalse(a.routes or a.recent or a.sides or a.lags)
        with self.assertRaises(ValueError):
            a.settle(True)
        with self.assertRaises(ValueError):
            a.decline()

    def test_unpaid(self):
        a = Learner(encode, 0, 'scheduled', quota=0)
        offer = a.offer('a', 'x', (2, 3))
        self.assertFalse(offer.buy)
        with self.assertRaises(ValueError):
            a.settle(False)
        with self.assertRaises(ValueError):
            a.decline()
        self.assertEqual(a.settle(None), 'unpaid')
        self.assertEqual((a.moves, a.paid), (1, 0))
        self.assertFalse(a.routes or a.recent or a.sides or a.lags or a.sealed)
        self.assertEqual(sum(a.events.values()), 0)

    def test_pre_move_bayes(self):
        # Change the whole board history between commitment and receipt.
        row, pair, gold = self.rows[0]
        for bit in range(2):
            a = Learner(encode, 2, 'every')
            a.delay.rows = list(row)
            q = a.prior(('a', 'x'))
            answer = a.offer('a', 'x', pair)
            for p in range(8):
                a.observe(p)
            a.settle(answer.choice == bit)
            likelihood = np.array([[.94 if (v^s) == bit else .06 for s in (0, 1)]
                                   for v in gold])
            post = q*likelihood
            post /= post.sum()
            np.testing.assert_allclose(a.recent['a', 'x'], post, atol=1e-14)
            np.testing.assert_allclose(a.sides['a'], post.sum(0))
            np.testing.assert_allclose(a.lags['x'], post.sum(1))

    def test_audit_by_phrase(self):
        for mode, expected in [('soft', 2), ('silent', 0)]:
            a = Learner(encode, 0, mode)
            a.lags['x'] = np.eye(8)[0]
            a.sides = {s: np.array([1., 0.]) for s in 'abcd'}
            a.observe(0)
            counts = dict.fromkeys('abcd', 0)
            for s in 'abcd'*8:
                offer = a.offer(s, 'x', (1, 99))
                counts[s] += offer.buy
                a.settle(True if offer.buy else None)
            self.assertEqual(list(counts.values()), [expected]*4)

    def test_quota_is_precommitted(self):
        for phase, quota in ((0, 0), (3, 1), (1, 117), (2, 389), (0, 512)):
            a = Learner(encode, phase, 'scheduled', quota=quota)
            for i in range(512):
                answer = a.offer('a', 'x', (3, 89))
                a.settle(bool(i%2) if answer.buy else None)
                self.assertEqual(a.paid, ((i+1)*quota+128*phase)//512)
            self.assertEqual(a.paid, quota)

    def test_versions(self):
        a = Learner(encode, 0, 'every')
        self.teach(a, 0, 0)
        item = ('a', 'x')
        self.assertEqual(a.versions[item], 0)
        frozen = a.prior(item, frozen=True).copy()
        features = [distances(row, ab) for row, ab, _ in self.rows]
        answers = [a.predict(item, f, frozen=True) for f in features]
        for i, (lag, sign) in enumerate(((6, 0), (6, 1), (0, 0)), 1):
            self.teach(a, lag, sign)
            self.assertEqual(a.versions[item], 2*lag+sign)
            self.assertGreaterEqual(a.switches, i)
            np.testing.assert_array_equal(a.prior(item, frozen=True), frozen)
            self.assertEqual([a.predict(item, f, frozen=True) for f in features], answers)
        self.assertEqual(a.paid, 128)

    def test_new_game_preserves_knowledge(self):
        a = Learner(encode, 0, 'every')
        self.teach(a, 6, 1)
        posterior = a.prior(('a', 'x')).copy()
        other = deepcopy(a)
        a.clear_board()
        self.assertEqual(a.delay.rows, [0]*8)
        self.assertNotEqual(other.delay.rows, a.delay.rows)
        np.testing.assert_array_equal(a.prior(('a', 'x')), posterior)
        self.assertEqual(a.active('x'), other.active('x'))
        self.assertEqual(a.paid, other.paid)

    def test_sealed_posterior_detached(self):
        a = Learner(encode, 0, 'every')
        self.teach(a, 0, 0)
        item = ('a', 'x')
        snapshot = a.prior(item, frozen=True)
        original = snapshot.copy()
        snapshot.fill(0.)
        alternative = np.zeros((8, 2))
        alternative[4, 1] = 1.
        a.accept(item, alternative)
        alternative.fill(.5)
        self.assertEqual(a.prior(item).argmax(), 9)
        np.testing.assert_array_equal(a.prior(item, frozen=True), original)
        self.assertEqual((a.moves, a.paid), (32, 32))

    def test_invalid_calibration(self):
        a = Learner(encode, 0)
        q = np.ones((8, 2))/16
        item = ('a', 'x')
        for invalid in (q.T, 1.1*q, q*np.nan, -q):
            with self.assertRaises(ValueError):
                a.accept(item, invalid)
        a.offer('a', 'x', (0, 1))
        with self.assertRaises(ValueError):
            a.accept(item, q)
        with self.assertRaises(ValueError):
            Learner(encode, 0, 'local').accept(item, q)
        self.assertFalse(a.recent or a.lags or a.sides)

    def test_same_board_different_order(self):
        a = Learner(encode, 0, 'every')
        self.teach(a, 1, 0)
        boards, calls = [], []
        for order in ([0, 4, 99, 95], [99, 4, 0, 95], [0, 95, 99, 4]):
            board = GoBoard(10)
            a.clear_board()
            for stone in order:
                board.play(stone)
                a.observe(stone)
            boards.append(board)
            calls.append(a.predict(('a', 'x'), a.delay.features((11, 88)))[0])
        for board in boards[1:]:
            self.assertEqual(boards[0].board, board.board)
            self.assertEqual(boards[0].legal_moves(), board.legal_moves())
        self.assertEqual(calls, [1, 0, 1])

    def test_cross_query(self):
        a = Learner(encode, 1, 'every')
        base = a.prior(('b', 'y')).copy()
        self.teach(a, 6, 1)
        np.testing.assert_array_equal(a.prior(('b', 'y')), base)
        self.assertGreater(a.prior(('b', 'x'))[6].sum(), .8)
        self.assertGreater(a.prior(('a', 'y'))[:, 1].sum(), .8)
        self.assertNotIn(('b', 'x'), a.recent)
        self.assertNotIn(('a', 'y'), a.recent)
        self.assertEqual(a.active('y'), 0)
        self.assertNotIn('y', a.routes)

    def test_local_control(self):
        a = Learner(encode, 0, 'local')
        base = a.prior(('b', 'x')).copy()
        for row, pair, gold in self.rows:
            a.delay.rows = list(row)
            answer = a.offer('a', 'x', pair)
            a.settle(answer.choice == gold[6] if answer.buy else None)
        np.testing.assert_array_equal(a.prior(('b', 'x')), base)
        self.assertFalse(a.lags or a.sides)
        self.assertIn('x', a.routes)
        self.assertIn(('a', 'x'), a.recent)

    def test_stale_edge_invalidated(self):
        a = Learner(encode, 2, 'every')
        for t, s in [('a', 'x'), ('b', 'y'), ('c', 'z'), ('b', 'x')]:
            a.offer(t, s, (0, 1))
            a.settle(True)
        self.assertEqual(set(a.recent), {('c', 'z'), ('b', 'x')})

    def test_lifecycle(self):
        c = Contest()
        trace = [c.settle(np.array(p), 0) for p in
                 [(1., 1., 0.)]*4+[(0., 1., 1.)]*5+[(1., 1., 0.)]*5]
        self.assertEqual(trace[:3], ['freeze', 'freeze', 'expand'])
        self.assertEqual([e for e in trace if e in ('sleep', 'wake')], ['sleep', 'wake'])
        self.assertEqual(c.used, {0, 2})
        self.assertEqual(c.current, 2)
        self.assertEqual(c.count, 14)


class TestSailProtocol(unittest.TestCase):
    def test_untaught_combinations(self):
        for seed in SEEDS:
            stages, order, held = syllabus(seed)
            trained = {t.query() for row in stages for t in row}
            self.assertFalse(trained & {t.query() for t in held})
            self.assertEqual(stages[0], stages[6])
            lag = [{t.signal: t.lag for t in row} for row in stages]
            self.assertEqual(lag[4], lag[5])
            self.assertEqual(sum(lag[0][k] != v for k, v in lag[4].items()), 4)
            self.assertEqual([sum(t.changed for t in row) for row in stages],
                             [0, 0, 0, 0, 0, 4, 0, 0])
            for row in order:
                for j in range(0, 64, 8):
                    self.assertEqual(sorted(row[j:j+8]), list(range(8)))

    def test_independent_panel(self):
        panel = Panel(17113)
        a = Learner(encode, 0)
        task = syllabus(17113)[0][0][0]
        score = panel.score(a, task)
        pred = [a.predict(task.query(), f)[0] for f in panel.features[8]]
        self.assertEqual(score, np.mean(pred == (panel.y[:, task.lag]^task.sign)))
        self.assertEqual((a.paid, a.moves), (0, 0))
        self.assertFalse(a.routes or a.recent or a.by_text)

    def test_trajectory_costs(self):
        seed = 17101
        stages, order, _ = syllabus(seed)
        lang = {t.text: encode(t.text) for row in stages for t in row}
        panel = Panel(seed)
        deep = play(seed, True, 'deep', lang, panel, 0)
        fifo = play(seed, True, 'fifo', lang, panel, 0)
        self.assertEqual(deep['checksum'], fifo['checksum'])
        active = play(seed, True, 'soft', lang, panel, 0)
        for d in (active, deep):
            self.assertEqual(len(d['games']), 16)
            self.assertEqual(len(d['log']), 8)
            rng = random.Random(seed+171717)
            wrong = paid = 0
            for audit, (hits, buys), stage in zip(d['checks'], d['log'], order, strict=True):
                self.assertEqual(len(hits), 64)
                self.assertEqual(len(buys), 64)
                per_task = [0]*8
                for j, bit in zip(stage, buys, strict=True):
                    per_task[j] += int(bit)
                    paid += int(bit)
                    wrong += int((rng.random() < .06) and bit == '1')
                self.assertEqual(per_task, audit['cost'])
                for i, n80 in enumerate(audit['n80']):
                    if n80 is not None:
                        self.assertTrue(0 <= n80 <= per_task[i])
                    if audit['entry'][i] >= .8:
                        self.assertEqual(n80, 0)
            self.assertEqual((d['paid'], d['wrong']), (paid, wrong))
            self.assertEqual(sum(d['events'].values()), paid)
            self.assertEqual(d['stored'], d['sealed']*16*8)


if __name__ == '__main__':
    unittest.main()
