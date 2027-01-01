"""Offline tests for the post-hoc E9b paired-word protocol."""
import json
import unittest

import numpy as np

from analysis import weave_alias as aliases


class AliasTests(unittest.TestCase):
    def test_requires_two_registered_pairs_and_evidence_in_both_forms(self) -> None:
        pairs = {3: ('First Pebble 72 rule.', 'PEBBLE rule 72 again!')}
        self.assertEqual(aliases.dictionary(pairs), {})
        pairs[8] = ('First Lark rule 47', 'Lark rule 47 again?')
        table = aliases.dictionary(pairs)
        self.assertEqual(table, {'pebble':3, '72':3, 'lark':8, '47':8})
        self.assertEqual(aliases.route('PEBBLE 72, pebble', table), 3)
        self.assertIsNone(aliases.route('First again rule', table))
        self.assertIsNone(aliases.route('Lark and 72', table))
        self.assertIsNone(aliases.route('Pebbles', table))

    def test_shared_evidence_is_removed_even_if_numerically_frequent(self) -> None:
        table = aliases.dictionary({10: ('Green green name', 'Green tag name'),
                                    11: ('Green tag', 'GREEN tag')})
        self.assertEqual(table, {'name':10, 'tag':11})
        self.assertIsNone(aliases.route('green', table))
        self.assertIsNone(aliases.route('name tag', table))

    def test_illustrative_failures_are_routes_only(self) -> None:
        rows = aliases.examples()
        self.assertEqual([r['selected'] for r in rows], [0, None, None, 0])
        self.assertTrue(all(set(r) == {'change','text','selected'} for r in rows))

    def test_qualification_cannot_be_gained_by_rewriting_h(self) -> None:
        y = np.tile([1, -1], (3, 64))
        answers = np.repeat(y[:, None], 3, axis=1)
        reg = np.array([True, False, True])
        answers[2, 1, :13] *= -1
        expected = [True, False, False]
        np.testing.assert_array_equal(aliases.qualified(y, answers, reg), expected)
        answers[:, 2] *= -1
        answers[1, 0] *= -1
        np.testing.assert_array_equal(aliases.qualified(y, answers, reg), expected)

    def test_unbalanced_truth_and_empty_student_groups(self) -> None:
        y = np.array([[-1, 1, 1, 1]])
        initial = np.ones_like(y)
        record = aliases.measure(y, initial, y)
        self.assertEqual(record['prior'], .5)
        empty = aliases.measure(y[:0], y[:0], y[:0])
        summary = aliases.pooled([record, empty, record])
        self.assertEqual(summary['students'], 2)
        self.assertEqual(summary['gain'], [.5]*3)
        self.assertEqual(summary['flips'], 2)

    def test_optional_archive(self) -> None:
        if not aliases.OUTPUT.exists():
            self.skipTest('Optional E9b diagnostic not installed')
        r = json.loads(aliases.OUTPUT.read_text())
        self.assertEqual(r['seeds'], list(aliases.SEEDS))
        flags = r['totals']
        self.assertEqual(flags['qualified_before'], flags['qualified_after'])
        self.assertEqual(r['old']['HGV']['routed_drift'], 0)
        self.assertEqual(flags['correct_owner'], flags['registrations'])
        for family in ('T','P','H'):
            new = [v['new']['all'][family] for v in r['students']]
            self.assertEqual(r['new']['all'][family], aliases.pooled(new))
            if family in ('T', 'P'):
                self.assertEqual(r['new']['registered'][family]['flips'], 0)
        for v in r['students']:
            self.assertEqual(v['registrations'], v['lexical_evidence'])
            for k, outcomes in enumerate(v['owners']):
                self.assertIn(outcomes, ([None]*3, [k]*3))


if __name__ == '__main__':
    unittest.main()
