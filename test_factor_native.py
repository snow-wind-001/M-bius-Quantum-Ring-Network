"""Offline E8 native output checks. No student files, model or GPU needed."""
import json
import unittest

import numpy as np

from experiments import factor_native as audit


class NativeTests(unittest.TestCase):
    def test_no_marginal_rounding_or_cross_question_merge(self) -> None:
        index = np.array([[0, 1, 1], [1, 0, 1]])
        next_value = np.nextafter(1., 2.)
        m = np.array([[1., 1., next_value], [1., -1., 1.]])
        keys, values, inverse = audit.distinct(index, m)
        self.assertEqual(len(keys), 4)
        np.testing.assert_array_equal(keys[inverse], index)
        np.testing.assert_array_equal(values[inverse], m)

    def test_class_weighting_and_seed_specific_syllabus(self) -> None:
        y = np.ones((2, 6, 5, 8), dtype=int)
        y[..., :2] = -1
        sealed = np.array([[False, False, True, True, True, True],
                           [True, True, True, True, False, False]])
        measures = dict(forced=(y > 0), exact=(y > 0) & sealed[:, :, None, None])
        summary = audit.summarize(y, sealed, measures)['summary']
        for f in audit.FAMILIES:
            self.assertEqual(summary['taught'][f]['forced'], [.5]*3)
            self.assertEqual(summary['taught'][f]['exact'], [0.]*3)
            self.assertEqual(summary['sealed'][f]['exact'], [.5]*3)
            self.assertEqual(summary['sealed'][f]['n'], 64)
        with self.assertRaises(ValueError):
            audit.summarize(y, ~sealed, measures)

    def test_recompute_archived_balanced_results(self) -> None:
        if not audit.OUT.exists():
            self.skipTest('Optional archived results not installed')
        r = json.loads(audit.OUT.read_text())
        self.assertEqual(r['seeds'], list(range(8101, 8133)))
        self.assertEqual(r['audit']['factor']['logged_mismatches'], 0)
        self.assertEqual(r['audit']['evaluations_per_arm'], int(np.prod(audit.SHAPE)))
        sealed = np.zeros(audit.SHAPE[:2], dtype=bool)
        for i, row in enumerate(r['students']):
            self.assertEqual(len(row['held_indices']), 4)
            sealed[i, row['held_indices']] = True
        for mode, result in r['results'].items():
            info = {k: np.asarray(v) for k, v in result['sums_by_sign'].items()}
            n = info['count']
            self.assertEqual(n.shape, (*audit.SHAPE[:-1], 2))
            np.testing.assert_array_equal(n.sum(-1), 128)
            self.assertTrue(np.all(info['exact'] <= info['forced']))
            self.assertTrue(np.all(info['exact'] <= info['top_ab']))
            for name, mask in [('sealed', sealed), ('taught', ~sealed)]:
                for j, form in enumerate(audit.FAMILIES):
                    stats = result['summary'][name][form]
                    for metric in ('forced', 'exact', 'top_ab', 'mass'):
                        expected = (info[metric]/n)[:, :, j][mask].mean()
                        self.assertAlmostEqual(stats[metric][0], expected, places=13)
                    if mode == 'question_only':
                        self.assertEqual(stats['forced'][0], .5)


if __name__ == '__main__':
    unittest.main()
