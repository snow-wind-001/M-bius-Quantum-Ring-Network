"""Deterministic offline checks for E36 language calibration and charged local audits."""
import unittest

import numpy as np

from mqr.studies.cove_query import BITS, ClearAddress, Conventions, lexical, resolve
from mqr.studies.cove_query_audit import AuditedProfile
from mqr.studies.cove_query_words import COACH, NEW
from mqr.studies.prism_words import DECK


class QueryCheck(unittest.TestCase):
    def test_decks_disjoint(self):
        self.assertFalse(set(NEW) & set(DECK))
        self.assertEqual(len(set(NEW)), 124)
        self.assertFalse(set(w for g in COACH for w in g[:3]) & set(w for g in COACH for w in g[3:]))

    def test_clear_address(self):
        class Stub:
            def encode(self, field, phrase):
                return [0, 0, 1, 0, 0, 0]
        src = ClearAddress(Stub())
        self.assertEqual(np.argmax(src.encode(1, '上回白棋放子的地方')), 0)
        self.assertEqual(lexical(1, '上次黑方走在哪儿'), 1)
        self.assertEqual(lexical(1, '倒数第八次黑方落子'), 4)
        self.assertEqual(lexical(1, '不是十六手前，请看三十二手前'), 5)
        self.assertIsNone(lexical(1, '要么三手要么八手'))

    def test_idempotence_and_abstention(self):
        x = np.arange(6)
        for text in ('落子气数', '不明白', '看这个点离中心的距离'):
            y = resolve(0, text, x)
            np.testing.assert_array_equal(y, resolve(0, text, y))
        np.testing.assert_array_equal(x, np.arange(6))
        with self.assertRaises(ValueError):
            resolve(0, '测试', np.full(6, np.nan))

    def test_pre_feedback_and_budget(self):
        p = Conventions()
        p.begin(1, '回看两轮', np.zeros(6))
        p0 = p.prob.copy()
        menu = np.eye(6)
        ask = p.offer(menu)
        menu[:] = 0
        self.assertEqual(ask.decision, 0)
        self.assertEqual(p.paid, 0)
        with self.assertRaises(RuntimeError):
            p.close()
        with self.assertRaises(RuntimeError):
            p.offer(menu)
        p.answer(0)
        with self.assertRaises(RuntimeError):
            p.answer(0)
        np.testing.assert_array_equal(p.prob, p0)
        self.assertAlmostEqual(p.posterior()[2], .98)
        self.assertIsNone(p.offer(np.eye(6)))
        p.close()
        self.assertEqual(p.paid, 1)
        self.assertAlmostEqual(p.predict(1, '往前看16轮', np.zeros(6))[5], .98)
        for i in range(3):
            self.assertAlmostEqual(p.prob @ BITS[:, i], .5)

    def test_noninformative_offers_are_free(self):
        p = Conventions()
        p.begin(0, '新棋串', None)
        self.assertIsNone(p.offer(np.ones((2, 6))))
        p.close()
        self.assertEqual(p.paid, 0)
        np.testing.assert_array_equal(p.prob, np.full(16, 1/16))

    def test_three_max(self):
        p = Conventions()
        p.begin(0, '观察', np.zeros(6))
        for _ in range(5):
            o = p.offer(np.eye(6))
            if o is not None:
                p.answer(0)
        p.close()
        self.assertEqual(p.paid, 3)

    def test_four_local_identifications(self):
        for bits in range(16):
            s = AuditedProfile('alternate')
            for i in range(4):
                x = np.eye(6)[(0, 2, 3, 0)[i]] * 10
                s.begin(int(i == 3), COACH[i][0], x)
                ask = s.offer(np.eye(6))
                before = s.bits
                s.answer(ask.decision ^ ((bits >> i) & 1))
                self.assertEqual((s.bits ^ before) & ~(1 << i), 0)
                with self.assertRaises(ValueError):
                    s.answer(1)
                self.assertIsNone(s.offer(np.eye(6)))
                s.close()
            self.assertEqual(s.paid, 4)
            self.assertEqual(s.bits, bits)

    def test_alternating_rechecks(self):
        s = AuditedProfile()
        paid = []
        for t in range(3):
            for i in range(4):
                x = np.eye(6)[(0, 2, 3, 0)[i]] * 10
                s.begin(int(i == 3), COACH[i][t], x)
                offer = s.offer(np.eye(6))
                if offer is not None:
                    with self.assertRaises(RuntimeError):
                        s.close()
                    s.answer(offer.decision)
                s.close()
            paid.append(s.paid)
        self.assertEqual(paid, [4, 6, 8])

    def test_information_bound(self):
        # Exhaust every ordered decision tree adaptively choosing 0..4 bits, conditioning
        # on the all-unchanged transcript. Every marked branch isolates a singleton.
        candidates = (0, 1, 2, 4, 8)
        def best(choices, depth):
            if not choices or depth == 0:
                return int(len(choices) > 0)
            return max(sum(best(tuple(s for s in choices if ((s >> i) & 1) == b), depth-1)
                           for b in (0, 1)) for i in range(4))
        self.assertEqual([best(candidates, k) for k in range(5)], [1, 2, 3, 4, 5])


if __name__ == '__main__':
    unittest.main()
