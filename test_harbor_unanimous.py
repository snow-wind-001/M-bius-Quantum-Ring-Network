"""Offline checks of the E13 transfer intervention and paired summaries."""
from __future__ import annotations

from itertools import product
import unittest

import numpy as np

from experiments import harbor_unanimous as u
from mqr.studies.harbor_prompt import bodies
from mqr.studies.relay_student import Query
from test_harbor_checkpoint import KEY, student


class TransferTests(unittest.TestCase):
    def test_only_reserved_names_reordered_and_identity_locations_used(self) -> None:
        with self.assertRaises(ValueError):
            u.course(15301)
        for seed in u.SEEDS:
            ids, rules = u.course(seed)
            self.assertEqual((ids, rules), u.course(seed))
            original = u.m.course(seed)[0]
            self.assertEqual(sorted(ids), sorted(original[64:]))
            self.assertFalse(set(ids) & set(original[:64]))
            refs = u.m.curriculum(seed-4000)[0]
            for i, rule in zip(ids, rules, strict=True):
                self.assertEqual(rule[:3], tuple(refs[j] for j in u.m.TRIPLES[i]))
                self.assertEqual(len({j//2 for j in rule[:3]}), 3)
                self.assertIn(rule[-1], (-1, 1))

    def test_physical_labels_polarity_and_distractors(self) -> None:
        truth = np.ones((8, 5, 4), int)
        x = np.array(list(product((-1,1), repeat=3)))
        truth[:, 0, 0], truth[:, 1, 1], truth[:, 4, 0] = x.T
        p = (0, 3, 8, 1)
        expected = np.array([1,-1,-1,-1,-1,-1,-1,1])
        np.testing.assert_array_equal(u.labels(truth, p), expected)
        truth[:, :, 2:] *= -1
        truth[:, 2:4] *= -1
        np.testing.assert_array_equal(u.labels(truth, (8,3,0,-1)), -expected)
        np.testing.assert_array_equal(np.bincount(u.counts(truth, p)), [1,3,3,1])

    def test_probe_runs_without_changing_parent_or_sibling(self) -> None:
        s = student()
        s.context.fast[1] = np.eye(7)[1]
        frozen = s.w.copy()
        child, other = u.branch(s, 'after'), u.branch(s, 'no_law')
        np.testing.assert_array_equal(other.context.priors()[1], np.full(7, 1/7))
        self.assertGreater(child.context.priors()[1][1], .8)
        self.assertEqual(u.branch(s, 'reset').context.use, [False, False])
        rule = (0, 2, 4, 1)
        lessons = []
        for j in range(12):
            ep = u.draw(66117710+j)
            lessons.append((ep, ep.truth, np.array([2,30]), u.labels(ep.truth, rule),
                            np.ones((32,2), int)))
        truth = np.vstack([u.draw(66117750+i).truth for i in range(4)])
        panel = truth, u.labels(truth, rule)[None, :]
        queries = [(text, Query(s.parent.c[j % 2,1:], 0., 1.)) for j,text in enumerate(bodies(KEY))]
        vocab = np.tile([-1, 1, 1], (1,3,1))
        ctx = [lessons], panel, panel, [u.m.TRIPLES.index(KEY)], [2], {KEY:queries}, vocab
        row = u.measure(child, 0, ctx, u.counts(truth, rule))
        self.assertTrue(row['identified'] and row['qualified'])
        self.assertEqual((row['balanced'], row['min_cell']), (1., 1.))
        self.assertEqual(row['paid'], child.paid)
        for parent in (s, other):
            self.assertFalse(parent.ledger)
            self.assertEqual(parent.paid, 0)
            np.testing.assert_array_equal(parent.w, frozen)
            np.testing.assert_array_equal(parent.context.fast[1], np.eye(7)[1])

    def test_failed_targets_kept_and_double_misses_counted(self) -> None:
        def record(n: int | None) -> dict:
            row = dict.fromkeys(u.FIELDS, 0)
            return dict(row, n80=n, reached=n is not None, capped=n or 16, cap18=n or 18)
        before = [record(n) for n in (8, None, 4, None)*2]
        after = [record(n) for n in (4, 16, None, None)*2]
        result = u.summarize([dict(train=before, before=before, after=after, no_law=before,
                                   reset=before, changed=0, checks=14)])
        summary = result['comparisons']['after_minus_before']
        self.assertEqual(summary['paired'], dict(both=2, gain_mean=.5, only_after=2,
                                                only_control=2, neither=2))
        self.assertEqual(result['means']['after']['hits'], [0,2,2,2,2,2,2,4])
        self.assertEqual(result['means']['after']['cap18'], 14.)
        self.assertIsNone(result['extrapolated_queries'])


if __name__ == '__main__':
    unittest.main()
