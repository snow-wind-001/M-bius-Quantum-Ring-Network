"""Synthetic offline tests for E18 quantitative modifier transfer."""

import unittest
from types import SimpleNamespace

import numpy as np

from experiments.sound_novel import PHRASES, Quantitative, course, infer
from mqr.studies.sound_agent import Record


def learner(mode: str = "oracle") -> Quantitative:
    pupil = Quantitative(lambda _: SimpleNamespace(logit=0.), mode, dict(zip(PHRASES, range(8))))
    for i in range(8):
        pupil.observe(19 + i)
    return pupil


class NovelTest(unittest.TestCase):

    def test_all_maps_need_distinct_consistent_counts(self) -> None:
        for a in (1, 3, 5, 7):
            for b in range(8):
                facts = [(x, (a * x + b) % 8) for x in range(4)]
                self.assertIsNone(infer(facts[:-1]))
                self.assertEqual(infer(facts), (a, b))
                self.assertIsNone(infer(facts + [(0, (b + 1) % 8)]))
                self.assertIsNone(infer([(1, y) for _, y in facts]))
        self.assertIsNone(infer([(x, x) for x in (0, 2, 4, 6)]))

    def test_requires_two_distinct_registered_bases(self) -> None:
        p = learner()
        for i in range(2):
            p._register(("near", f"root{i}", ""), 2*i)
        for x, word in enumerate(PHRASES[:4]):
            p._register(("near", "root0", word), 2*((3*x+5) % 8))
        self.assertIsNone(p.formula)
        for x, word in enumerate(PHRASES[:4]):
            p._register(("near", "root1", word), 2*((1+3*x+5) % 8))
        self.assertEqual(p.formula, (3, 5))
        self.assertEqual(p.components(("near", "root1", PHRASES[7])), (3, 0))
        self.assertNotIn(PHRASES[7], p.shifts)
        self.assertNotIn(("root1", PHRASES[7]), p.exact)

    def test_declining_cannot_create_new_verified_facts(self) -> None:
        p = learner()
        p.confirmed = dict(zip(PHRASES[:4], range(4)))
        p.formula = (1, 0)
        p.address["r"] = 1
        p.polarity["near"] = 0
        key = ("near", "r", PHRASES[4])
        code = p.hint(key)
        record = Record(np.zeros(16, dtype=np.int32), code, paid=3)
        record.wins[:] = 3
        p.book[key] = record
        decision = p.offer(*key, (0, 99))
        self.assertFalse(decision.buy)
        with self.assertRaises(ValueError):
            p.settle(True)
        p.settle(None)
        self.assertEqual(p.paid, 0)
        self.assertIsNone(record.saved)
        self.assertFalse(p.exact)
        record.wins[code] -= 1
        self.assertTrue(p.offer(*key, (0, 99)).buy)

    def test_no_new_words_before_held_interval(self) -> None:
        for domain in ("affine", "random", "break"):
            stages, orders, _ = course(18401, domain)
            old = {t.key[2] for s in stages[:6] for t in s}
            new = {t.key[2] for s in stages[6:10] for t in s}
            self.assertFalse(old & new)
            self.assertEqual(new, set(PHRASES[4:]))
            self.assertEqual(stages[0], stages[10])
            for order in orders:
                self.assertEqual([order.count(i) for i in range(8)], [16] * 8)

    def test_table_has_no_count_access(self) -> None:
        for variant in ("isolated", "table", "table_stop"):
            self.assertFalse(learner(variant).features)

    def test_break_only_changes_unseen_words(self) -> None:
        affine, order, law = course(18402, "affine")
        broken, replay, other = course(18402, "break")
        self.assertEqual(law, other)
        self.assertEqual(replay, order)
        self.assertEqual(affine[:6], broken[:6])
        self.assertEqual(affine[10:], broken[10:])
        self.assertNotEqual(affine[6:10], broken[6:10])


if __name__ == "__main__":
    unittest.main()

