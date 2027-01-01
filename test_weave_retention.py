"""Offline checks of the E9 retention audit. Synthetic or archived data only."""
import json
import unittest

import numpy as np

from analysis import weave_retention as audit


class RetentionTests(unittest.TestCase):
    def test_cosine_not_dot_and_tie_to_new(self) -> None:
        old = np.array([[9., 0.], [-2., 0.]])
        new = np.array([[0., 1.]])
        probe = np.array([[1., 2.], [1., 1.], [1., .2], [-1., .5]])
        np.testing.assert_array_equal(audit.mask_old(old, new, probe), [False, False, True, True])
        np.testing.assert_array_equal(audit.mask_old(old, new[:0], probe), True)
        with self.assertRaises(ValueError):
            audit.mask_old(old, new, np.zeros((1, 2)))

    def test_drift_can_cancel_in_balanced_accuracy(self) -> None:
        y = np.array([[-1, -1, -1, 1], [-1, 1, 1, 1]])
        record = audit.stats(y, np.ones_like(y), -np.ones_like(y))
        self.assertEqual((record['flips'], record['lost'], record['gained']), (8, 4, 4))
        self.assertEqual((record['old'], record['ba'], record['loss']), (.5, .5, 0))
        self.assertEqual(audit.stats(y, y, np.ones_like(y))['loss'], .5)
        # Exact scalar changes need not flip any signs.
        self.assertEqual(audit.stats(y, y, y*.01)['flips'], 0)
        with self.assertRaises(ValueError):
            audit.stats(abs(y), y, y)

    def test_masked_group_count_and_bit_order(self) -> None:
        kinds = np.array(['base', 'T', 'P', 'H', 'G', 'V'])
        y = np.tile([1, -1], (6, 4))
        changed = y.copy()
        changed[3:] *= -1
        record = audit.old_stats(y, y, changed, kinds)
        self.assertEqual(record['TP']['flips'], 0)
        self.assertEqual(record['HGV']['flips'], 24)
        self.assertEqual(audit.pack(changed), ['aa']*3+['55']*3)

    def test_archive_recomputes_seed_aggregate(self) -> None:
        if not audit.OUT.exists():
            self.skipTest('Optional archived retention replay unavailable')
        report = json.loads(audit.OUT.read_text())
        self.assertEqual(report['seeds'], list(audit.SEEDS))
        rows = report['rows']
        idx = np.random.default_rng(9181).integers(32, size=(10000, 32))
        self.assertEqual(report['summary']['empty']['HGV']['ba'][0], .5)
        for mode in audit.MODES:
            for key in audit.SUBSETS:
                records = [r['results'][mode][key] for r in rows]
                combined = audit.aggregate(records, idx)
                self.assertEqual(combined, report['summary'][mode][key])
                self.assertEqual(combined['flips'], combined['lost']+combined['gained'])
                self.assertEqual(combined['rows'], 128*combined['prompts'])
                if key in ('base', 'TP'):
                    self.assertEqual(combined['max_abs_score_change'], 0.)
        self.assertEqual(report['fallback']['new_H']['prompts'], 1024)


if __name__ == '__main__':
    unittest.main()
