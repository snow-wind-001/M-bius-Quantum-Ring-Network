"""Offline E12 tests. No curriculum, game labels, or student checkpoints."""
from collections import Counter
from itertools import combinations, permutations
import json
import unittest

import numpy as np

from experiments import tide_encode as enc
from mqr.studies import stride_language, tide_language as lang
from mqr.studies.relay_language import lexemes


class TideLanguageTests(unittest.TestCase):
    def test_name_order_and_unique_triple_prompts(self) -> None:
        self.assertEqual(lang.NAMES, stride_language.NAMES)
        self.assertEqual(lang.TRIPLES, tuple(combinations(range(10), 3)))
        texts = lang.corpus()
        self.assertEqual(len(set(texts)), 480)
        self.assertFalse(set(texts) & set(stride_language.corpus()))
        words = {s.lower() for s in lang.NAMES}
        for k, triple in enumerate(lang.TRIPLES):
            a, b, c = [lang.NAMES[i].lower() for i in triple]
            for f, family in enumerate(lang.FAMILIES):
                body = lang.bodies(family, *triple)
                self.assertEqual(texts[120*f+k], lang.PREFIX+body+lang.SUFFIX)
                mentions = [word for word in lexemes(body) if word in words]
                self.assertEqual(mentions, [[a,b,c], [a,b,c], [c,b,a], [b,c,a]][f])
                for reordered in permutations(triple):
                    self.assertEqual(body, lang.bodies(family, *reordered))

    def test_bad_forms_and_indices(self) -> None:
        for bad in ((0,1,0), (3,3,3), (-1,0,1), (0,1,10), (False,2,3), (1,2.,3)):
            with self.assertRaises(ValueError):
                lang.bodies('T', *bad)
        for form in (-1, 4, 'T', True, 2.5):
            with self.assertRaises(ValueError):
                lang.text(0, 1, 2, form)
        with self.assertRaises(ValueError):
            lang.bodies('V', 0, 1, 2)

    def test_retrieval_uses_only_visible_vectors(self) -> None:
        a = np.eye(120)
        matrix = np.vstack([3*a, -a, -.5*a, np.roll(a, 1, axis=0)])
        result = enc.retrieval(matrix)
        self.assertEqual((result['H']['hits'], result['H']['via_p']), (120, 120))
        self.assertEqual((result['U']['hits'], result['U']['via_t']), (0, 120))
        np.testing.assert_array_equal(result['U']['winners'], np.roll(np.arange(120), 1))
        matrix[100].fill(0)
        with self.assertRaises(ValueError):
            enc.retrieval(matrix)

    def test_archive_full_grid_and_renderer_invariants(self) -> None:
        report = json.loads(enc.REPORT.read_text())
        self.assertEqual(report['text'], lang.corpus())
        self.assertEqual(report['families'], list(lang.FAMILIES))
        self.assertEqual(report['triples'], [list(t) for t in lang.TRIPLES])
        self.assertEqual(report['residuals'], [-1,0,1])
        self.assertLess(report['max_abs_bias'], 1.)
        self.assertEqual(report['audit']['n'], 1440)
        self.assertFalse(report['unresolved_signed'])
        proxy = np.where(np.asarray(report['bias'])[:, None]+np.arange(-1,2) >= 0, 1, -1)
        a, b = report['ids']
        for key in ('native', 'calibrated'):
            grid = {k:np.asarray(v) for k,v in report[key].items()}
            self.assertTrue(all(v.shape == (480, 3) for v in grid.values()))
            np.testing.assert_array_equal(proxy, grid['forced'])
            np.testing.assert_array_equal(np.where(grid['delta'] >= 0, 1, -1), proxy)
            np.testing.assert_allclose(grid['delta'], grid['analytic'], atol=1e-3, rtol=0)
            winner = grid['top']
            np.testing.assert_array_equal(grid['top_sign'], np.where(winner == a, 1, np.where(winner == b, -1, 0)))
            np.testing.assert_array_equal(grid['hit'], np.isin(winner, (a,b)))
            self.assertTrue(((grid['mass'] >= 0) & (grid['mass'] <= 1)).all())
        attempted = np.asarray(report['attempts']) > 1
        self.assertEqual(report['evaluations'], 1442)
        np.testing.assert_array_equal(np.argwhere(attempted), [[15,2],[17,2]])
        for name, values in report['native'].items():
            np.testing.assert_array_equal(np.asarray(values)[~attempted],
                                          np.asarray(report['calibrated'][name])[~attempted])
        np.testing.assert_array_equal(np.asarray(report['calibrated']['top_sign'])[:, 0], -1)
        np.testing.assert_array_equal(np.asarray(report['calibrated']['top_sign'])[:, 2], 1)

    def test_archive_retrieval_concentration(self) -> None:
        result = json.loads(enc.REPORT.read_text())['retrieval']
        self.assertEqual((result['H']['strict_wins'], result['U']['strict_wins']), (120, 2))
        self.assertEqual(result['H']['winners'], list(range(120,240)))
        self.assertEqual(Counter(result['U']['winners']), {25:91, 24:19, 35:10})
        self.assertEqual(result['H']['ties']+result['U']['ties'], 0)

    def test_optional_local_cache(self) -> None:
        if not lang.CACHE.exists():
            self.skipTest('Optional local prompt arrays absent')
        report = json.loads(enc.REPORT.read_text())
        bank = lang.questions()
        self.assertEqual(tuple(bank.keys()), lang.TRIPLES)
        with np.load(lang.CACHE, allow_pickle=False) as cache:
            for i, triple in enumerate(lang.TRIPLES):
                for f, query in enumerate(bank[triple]):
                    idx = 120*f+i
                    np.testing.assert_array_equal(query.cue, cache['cue'][idx])
                    self.assertAlmostEqual(query.bias*query.scale, cache['question'][idx] @ cache['v'], places=11)
            for key in ('native','calibrated'):
                for name, table in report[key].items():
                    np.testing.assert_array_equal(cache[key+'_'+name], table)
            for key, reference in {'cue':report['retrieval'], **report['diagnostics']}.items():
                result = enc.retrieval(cache[key])
                for f in ('H','U'):
                    self.assertEqual(result[f]['winners'], reference[f]['winners'])
                    np.testing.assert_allclose(result[f]['gap'], reference[f]['gap'], rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
