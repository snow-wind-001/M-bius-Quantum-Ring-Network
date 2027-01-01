"""Offline E11 endpoint reconstruction, fee and paired-resampling invariants."""
import json
import unittest

import numpy as np

from analysis import stride_native as audit


class StrideNativeTests(unittest.TestCase):
    def test_signed_codes_preserve_zero_and_last_product(self) -> None:
        bits = np.random.default_rng(11381).choice([-1, 1], (73, 20))
        result = audit.signed(bits, np.array([1, -160, 0, 160]))
        np.testing.assert_array_equal(result[0], bits[:, 0]*bits[:, 4])
        np.testing.assert_array_equal(result[1], -bits[:, 15]*bits[:, 19])
        np.testing.assert_array_equal(result[2], 0)
        np.testing.assert_array_equal(result[3], -result[1])
        for invalid in (np.array([161]), np.array([-161]), np.array([1.0])):
            with self.assertRaises(ValueError):
                audit.signed(bits, invalid)

    def test_correct_counts_ignore_third_tokens_and_keep_frozen_bias(self) -> None:
        grid = np.tile([-1, -1, 1], (3, 3, 45, 1))
        grid[1, 0, 7, 2] = 0
        grid[:, 1, 2, 1] = 1
        grid[1:, 0, 2, 1] = 0
        truth = np.array([[1, -1, -1, 1], [1, 1, 1, -1]])
        correction = np.array([[1, -1, -1, 1], [0, 0, 0, 0]])
        data = audit.counts(grid, np.array([7, 2]), correction, truth)
        np.testing.assert_array_equal(data[0], [[4,4,4],[2,4,4],[4,4,4]])
        np.testing.assert_array_equal(data[1], [[1,3,1],[0,3,1],[0,3,1]])
        with self.assertRaises(ValueError):
            audit.counts(grid, np.array([45, 2]), correction, truth)

    def test_rejection_and_low_accuracy_penalized_even_when_proposal_is_cheap(self) -> None:
        correct = np.full((3, 3, 3), 1024)
        correct[1, 1, 0] = 921
        correct[2, :, 0] = 922
        correct[2, :, 2] = 0
        sample = dict(code=[0, 1, -2], paid=[10, 12, 14], correct=correct.tolist())
        result, metrics = audit.summarize([sample], [[0, 1, 2]], np.zeros((5, 1), dtype=int))
        self.assertEqual(result['published'], 2)
        self.assertEqual(result['paid'], 36)
        self.assertEqual(result['monitor'], 24)
        self.assertEqual(result['forced']['passed'], 2)
        self.assertEqual(result['original']['passed'], 1)
        self.assertEqual(result['supplement']['passed'], 2)
        self.assertAlmostEqual(float(metrics['original_cost'][0]), (24+24+14)/3)

    def test_probe_bill_cannot_hide_missing_monitor_or_resumed_label_purchases(self) -> None:
        data = dict(code=-7, paid=12, published=True, path=[[2, 1]]+[[4, -7]]*7,
                    decision=dict(code=-7, paid=12, proposal=-7))
        audit.check_bill(data, True)
        with self.assertRaises(ValueError):
            audit.check_bill(dict(data, paid=6), True)
        with self.assertRaises(ValueError):
            audit.check_bill(dict(data, path=[[2,1],[2,1]]+[[4,-7]]*6), True)

    def test_offline_cohort_and_paired_costs(self) -> None:
        if not audit.REPORT.exists():
            self.skipTest('No full E11 cohort summary present')
        report = json.loads(audit.REPORT.read_text())
        rows = report['data']
        self.assertEqual([s['seed'] for s in rows], list(audit.SEEDS))
        self.assertEqual(report['summary'], audit.aggregate(rows))
        original = json.loads(audit.PRIMARY.read_text())
        blocked = set(np.flatnonzero(~np.array(original['native']['hit'])[:45,2]))
        for s in rows:
            self.assertEqual(s['probes']['factor'][0], s['probes']['qwen'][0])
            self.assertEqual(s['probes']['ablated'], [s['probes']['factor'][0]]*5)
            self.assertEqual(len(s['held']), 8)
            self.assertTrue(set(s['held']) <= set(s['clean']))
            for branch in s['probes'].values():
                self.assertEqual(len(branch), 5)
                for stage in branch:
                    self.assertEqual(stage['pair'], s['held'])
            for entry in [*s['main'].values(), *(b for seq in s['probes'].values() for b in seq)]:
                correct = np.asarray(entry['correct'])
                live = np.asarray(entry['code']) != 0
                np.testing.assert_array_equal(correct[live, 0], correct[live, 2])
                self.assertTrue((correct[:, 1] <= correct[:, 0]).all())
                for i, pair in enumerate(entry['pair']):
                    if pair in blocked:
                        self.assertLessEqual(correct[i, 1, 0], 512)
        summary_path = audit.RESULTS/'stride_summary.json'
        if summary_path.exists():
            base = json.loads(summary_path.read_text())
            self.assertEqual(base['logs'], [s['trace'] for s in rows])
            results = report['summary']
            self.assertEqual(sum(r['all']['paid'] for r in results['main'].values()),
                             base['totals']['main'])
            self.assertEqual(sum(step['paid'] for r in results['probes'].values() for step in r.values()),
                             base['totals']['probes'])
            for method, change in results['change_32_minus_0'].items():
                ref = base['differences'][method+'-32']
                self.assertEqual(change['paid'], ref['paid'])
                self.assertEqual(change['forced_rate'], ref['qualified'])
                self.assertEqual(change['forced_cost'], ref['cost'])


if __name__ == '__main__':
    unittest.main()
