"""Offline E7 native audit checks. No deployment snapshots or GPU needed."""
import json
import unittest

import numpy as np

from experiments import compose_native as study


class NativeEndpointTests(unittest.TestCase):
    def test_balanced_before_pooling(self) -> None:
        truth = np.ones(study.SHAPE, dtype=int)
        truth[..., :32] = -1
        data = study.summarize(truth, {'forced': truth > 0, 'exact': truth < 0})
        for stats in data['groups']['new'].values():
            self.assertEqual(stats, dict(forced=.5, exact=.5, forced_raw=.75, exact_raw=.25))
        with self.assertRaises(ValueError):
            study.summarize(abs(truth), {'exact': truth > 0})

    def test_numerator_injection_and_untouched_question(self) -> None:
        rng = np.random.default_rng(2503)
        h = rng.normal(size=(128, 64))
        v = rng.normal(size=64)
        a = 6*np.sqrt((h**2).mean(1)+1e-6)
        b = h @ v/a
        m = rng.normal(size=128)
        y = h+np.outer(a*(m-b), v/(v @ v))
        np.testing.assert_allclose(y @ v/a, m, atol=1e-13, rtol=0)
        np.testing.assert_array_equal(study.sign(y @ v), study.sign(m))
        np.testing.assert_array_equal(h+np.outer(a*(b-b), v/(v @ v)), h)

    def test_frozen_rows_and_published_counts(self) -> None:
        if not study.OUT.exists():
            self.skipTest('Local audit not present')
        r = json.loads(study.OUT.read_text())
        self.assertEqual(r['seeds'], [7501, 7502, 7503, 7504])
        self.assertEqual(r['rules'], list(study.RULES))
        self.assertEqual(sum(z['cells'] for z in r['students']), 512)
        self.assertEqual(r['audit']['logged_action_changes'], 0)
        for mode, summary in r['summary'].items():
            self.assertEqual(r['audit'][mode]['analytic_flips'], 0)
            sums = summary['class_sums']
            n = np.asarray(sums['counts'])
            np.testing.assert_array_equal(n.sum(-1), 128)
            self.assertEqual(n.shape, (*study.SHAPE[:-1], 2))
            self.assertTrue((np.array(sums['exact']) <= np.array(sums['forced'])).all())
            for key in ('forced', 'exact', 'top_ab', 'mass'):
                new = np.array(sums[key])[:, 4:]/n[:, 4:]
                expected = new.mean(axis=(0, 1, 3))
                actual = [summary['groups']['new'][f][key] for f in r['forms']]
                np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)
        for form in r['summary']['question_only']['groups']['new'].values():
            self.assertEqual(form['forced'], .5)
            self.assertEqual(form['exact'], .5*form['top_ab'])


if __name__ == '__main__':
    unittest.main()
