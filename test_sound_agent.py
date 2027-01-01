"""Offline E18 audit: decision order, registration, representation and full games."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np

from analysis.sail_theory import MASKS, PAIR, opening, probe
from experiments.sound_play import Exam, REQUESTS, SEEDS, course, play
from mqr.studies.sound_agent import Navigator, Record, ballots

ITEM = ('near', 'hill', '')


def semantic(text: str) -> SimpleNamespace:
    """Deterministic stub. No cache or Qwen checkpoint required."""
    return SimpleNamespace(logit=.3)


def prepare(student: Navigator, m: int) -> None:
    student.clear_board()
    for pos in opening(m):
        student.observe(pos)


def teach(student: Navigator, item: tuple, code: int, m: int) -> str:
    prepare(student, m)
    offer = student.offer(*item, PAIR)
    verdict = offer.choice == (probe(m) >> code & 1)
    return student.settle(verdict if offer.buy else None)


class CertificateTests(unittest.TestCase):
    def test_tiered_inclusive_boundaries(self) -> None:
        for lead in range(6):
            for h in (None, 0, 1):
                scores = np.zeros(16, dtype=np.int32)
                scores[0] = lead
                row = Record(scores, h)
                for fast in (False, True):
                    out = row.plausible(fast)
                    for j in range(16):
                        ok = all(scores[k]-scores[j] < ((1 if fast else 2) if k == h else 3)
                                 for k in range(16))
                        self.assertEqual(bool(out[j]), ok)

    def test_seven_legal_boards_resolve_each_rule(self) -> None:
        for code in range(16):
            pupil = Navigator(semantic)
            for m in MASKS[:7]:
                teach(pupil, ITEM, code, m)
            row = pupil.book[ITEM]
            self.assertEqual(row.saved, code)
            self.assertEqual(pupil.hint(ITEM), code)
            self.assertEqual(len(pupil.changes), 1)
            self.assertEqual(pupil.changes[0][1], row.closed)
            self.assertEqual(len(row.ledger), row.paid)
            self.assertEqual(sum(row.wins), 8*row.paid)
            np.testing.assert_array_equal(row.wins, sum(ballots(b, 8) == y for b, y in row.ledger))

    def test_indistinguishable_do_not_commit(self) -> None:
        pupil = Navigator(semantic)
        for _ in range(24):
            teach(pupil, ITEM, 4, 0)
        row = pupil.book[ITEM]
        self.assertEqual(row.seen, 24)
        self.assertEqual(row.paid, 3)
        self.assertEqual(row.plausible().sum(), 8)
        self.assertIsNone(row.saved)
        self.assertFalse(pupil.changes)

    def test_first_version_survives_local_conflict(self) -> None:
        pupil = Navigator(semantic)
        pupil.polarity[ITEM[0]] = 1
        pupil.exact[ITEM[1:]] = 0
        pupil.address[ITEM[1]] = 0
        for m in MASKS[:7]:
            teach(pupil, ITEM, 6, m)
        row = pupil.book[ITEM]
        self.assertEqual((row.hint, row.saved), (1, 6))
        self.assertEqual(pupil.hint(ITEM), 1)
        self.assertGreater(pupil.conflicts, 0)
        self.assertEqual(row.wins[6]-row.wins[1], 3)
        # Pre-existing component odds can exceed the raw three-vote lead.
        self.assertGreater(.98*.97375/(.02*.00375), (47/3)**3)
        prepare(pupil, 0)
        out = pupil.offer(*ITEM, PAIR)
        self.assertFalse(out.buy)
        self.assertEqual(out.candidates, 1)
        # Characterize the historical shared mode. Its actual choice is still
        # controlled by the stale factors even when a unique rule was saved.
        self.assertGreater(pupil.belief(ITEM)[1], .75)
        self.assertEqual(out.choice, 1)
        self.assertEqual((probe(0) >> row.saved) & 1, 0)
        pupil.settle(None)
        self.assertEqual(pupil.changes, [[7, 7, list(ITEM), 6]])

    def test_hint_frozen_before_peeking_at_evidence(self) -> None:
        pupil = Navigator(semantic)
        teach(pupil, ITEM, 2, 0)
        pupil.polarity['near'] = 1
        pupil.address['hill'] = 2
        self.assertEqual(pupil.hint(ITEM), 5)
        teach(pupil, ITEM, 2, 1)
        self.assertIsNone(pupil.book[ITEM].hint)


class TransactionTests(unittest.TestCase):
    def test_observing_moves_does_not_change_prior_ballot(self) -> None:
        pupil = Navigator(semantic)
        prepare(pupil, 3)
        out = pupil.offer(*ITEM, PAIR)
        self.assertTrue(out.buy)
        pupil.observe(PAIR[out.choice])
        pupil.observe(77)
        self.assertNotEqual(pupil.delay.features(PAIR)[1], probe(3))
        self.assertEqual(pupil.paid, 0)
        for bad in (1, None, 'true', np.bool_(False)):
            with self.assertRaises(ValueError):
                pupil.settle(bad)
        with self.assertRaises(ValueError):
            pupil.clear_board()
        with self.assertRaises(ValueError):
            pupil.offer(*ITEM, PAIR)
        self.assertEqual(pupil.moves, 0)
        pupil.settle(False)
        self.assertEqual(pupil.book[ITEM].ledger, [(probe(3), 1-out.choice)])
        with self.assertRaises(ValueError):
            pupil.settle(True)

    def test_declining_has_no_evidence_and_no_cost(self) -> None:
        pupil = Navigator(semantic)
        with self.assertRaises(ValueError):
            pupil.offer(*ITEM, PAIR)
        prepare(pupil, 0)
        pupil.offer(*ITEM, PAIR)
        pupil.decline()
        self.assertEqual((pupil.moves, pupil.paid), (1, 0))
        self.assertEqual(pupil.book[ITEM].ledger, [])
        self.assertEqual(pupil.book[ITEM].seen, 1)
        with self.assertRaises(ValueError):
            pupil.decline()

    def test_unpaid_action_rejects_answers(self) -> None:
        pupil = Navigator(semantic, 'scheduled', horizon=1, quota=0)
        prepare(pupil, 0)
        self.assertFalse(pupil.offer(*ITEM, PAIR).buy)
        with self.assertRaises(ValueError):
            pupil.decline()
        with self.assertRaises(ValueError):
            pupil.settle(True)
        pupil.settle(None)
        self.assertFalse(pupil.book[ITEM].wins.any())
        with self.assertRaises(ValueError):
            pupil.offer(*ITEM, PAIR)

    def test_constant_rate_budget_every_phase(self) -> None:
        for quota in range(10):
            for phase in range(9):
                pupil = Navigator(semantic, 'scheduled', horizon=9, quota=quota, phase=phase)
                for t in range(9):
                    teach(pupil, ITEM, 3, t % 8)
                    self.assertEqual(pupil.paid, ((t+1)*quota+phase)//9)

    def test_queue_is_equivalent_but_short_misses_delayed_event(self) -> None:
        shared, queue, short = [Navigator(semantic, mode) for mode in ('shared', 'queue', 'short')]
        for m in MASKS:
            for pupil in (shared, queue, short):
                prepare(pupil, m)
            self.assertEqual(shared.delay.features(PAIR), queue.delay.features(PAIR))
            self.assertEqual(shared.delay.features(PAIR)[1] & 255, short.delay.features(PAIR)[1])
        prepare(short, 0)
        feature = short.delay.features(PAIR)
        prepare(short, 4)
        self.assertEqual(short.delay.features(PAIR), feature)
        self.assertNotEqual(probe(0) >> 14 & 1, probe(4) >> 14 & 1)


class LessonTests(unittest.TestCase):
    def test_composition_and_no_transfer_controls(self) -> None:
        shifted = ('near', 'hill', 'amber')
        query = ('near', 'wind', 'amber')
        for mode in ('shared', 'literal', 'isolated', 'cautious'):
            pupil = Navigator(semantic, mode)
            for item, code in ((ITEM, 12), (('near', 'wind', ''), 2), (shifted, 4)):
                for m in MASKS[:7]:
                    teach(pupil, item, code, m)
            if mode == 'isolated':
                self.assertEqual(pupil.components(query), (None, None))
            elif mode == 'literal':
                self.assertEqual(pupil.components(query), (None, 0))
            else:
                self.assertEqual(pupil.components(query), (5, 0))
            self.assertEqual(pupil.hint(query), 10 if mode == 'shared' else None)

    def test_course_order_overlap_and_operator_counterexample(self) -> None:
        seed = SEEDS[0]
        stages, order, hold = course(seed, 'cyclic')
        other, alternate_order, alternate_hold = course(seed, 'irregular')
        self.assertEqual(order, alternate_order)
        self.assertEqual(stages[0], stages[8])
        self.assertEqual(stages[:2], other[:2])
        self.assertTrue(all(Counter(o) == Counter({j: 16 for j in range(8)}) for o in order))
        keys = {t.key for group in stages for t in group}
        self.assertEqual(len(keys), 72)
        self.assertFalse(keys & {t.key for t in hold})
        roots = {t.key[1]: t.lag for t in stages[0]}

        def offsets(groups):
            out = {}
            for group in groups:
                for task in group:
                    _, root, op = task.key
                    if op:
                        out.setdefault(op, set()).add((task.lag-roots[root]) % 8)
            return out

        self.assertTrue(all(len(v) == 1 for v in offsets([*stages, hold]).values()))
        self.assertTrue(any(len(v) > 1 for v in offsets([*other, alternate_hold]).values()))

    def test_blind_exam_leaves_no_evidence(self) -> None:
        seed = SEEDS[0]
        exam = Exam(seed)
        pupil = Navigator(semantic)
        for trial in course(seed, 'cyclic')[2]:
            self.assertTrue(0 <= exam.rate(pupil, trial) <= 1)
        self.assertEqual((pupil.moves, pupil.paid), (0, 0))
        self.assertEqual(pupil.book, {})

    def test_offline_full_stream_cost_and_matched_queue(self) -> None:
        seed = SEEDS[0]
        exam = Exam(seed)
        language = {text: semantic(text) for pair in REQUESTS for text in pair}
        shared = play(seed, 'cyclic', 'shared', language, exam)
        queue = play(seed, 'cyclic', 'queue', language, exam)
        scheduled = play(seed, 'cyclic', 'scheduled', language, exam, shared['paid'])
        self.assertEqual(shared['trace'], queue['trace'])
        self.assertEqual(shared['stages'], queue['stages'])
        self.assertEqual(shared['paid'], scheduled['paid'])
        for row in (shared, queue, scheduled):
            self.assertEqual(len(row['games']), 40)
            self.assertEqual(row['paid'], sum(x['buys'].count('1') for x in row['stages']))
            self.assertEqual(row['paid'], sum(sum(x['cost']) for x in row['stages']))
            self.assertEqual(len(row['hold']), 11)
            self.assertEqual(row['score_bytes'], 72*16*4)
            for block in row['stages']:
                self.assertEqual(len(block['hits']), 128)
                for n, cost in zip(block['n80'], block['cost'], strict=True):
                    self.assertTrue(n is None or 0 <= n <= cost)


if __name__ == '__main__':
    unittest.main()
