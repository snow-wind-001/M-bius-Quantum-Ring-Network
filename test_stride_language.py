"""Offline E11 checks of opaque pairs, retrieval, and ternary Qwen output indexing."""
from __future__ import annotations

from itertools import combinations
import json
import unittest

import numpy as np

from experiments import stride_encode as enc
from mqr.studies import orbit_language as orbit
from mqr.studies import stride_language as lang
from mqr.studies import weave_language as weave
from mqr.studies.relay_language import lexemes


class StrideLanguageTests(unittest.TestCase):
    def test_pairs_opaque_distinct_unordered_and_canonical(self) -> None:
        names = {s.lower() for s in lang.NAMES}
        self.assertEqual(len(names), 10)
        self.assertFalse(names & {'ember', *(s.lower() for s in orbit.NAMES+weave.NAMES)})
        self.assertEqual(lang.PAIRS, tuple(combinations(range(10), 2)))
        docs = lang.corpus()
        self.assertEqual(len(set(docs)), 135)
        patterns = {f:set() for f in lang.FAMILIES}
        for k, (i, j) in enumerate(lang.PAIRS):
            a, b = lang.NAMES[i].lower(), lang.NAMES[j].lower()
            seen = []
            for form, f in enumerate(lang.FAMILIES):
                body = lang.bodies(f, i, j)
                words = lexemes(body)
                seen.append(set(words))
                self.assertEqual(body, lang.bodies(f, j, i))
                self.assertEqual(docs[k+45*form], lang.text(i, j, form))
                mentions = [word for word in words if word in names]
                self.assertEqual(mentions, [b, a] if f == 'H' else [a, b])
                patterns[f].add(tuple('<word>' if word in names else word for word in words))
            self.assertEqual(seen[0] & seen[1], {a, b})
        self.assertTrue(all(len(x) == 1 for x in patterns.values()))

    def test_reject_same_name_and_invalid_indices(self) -> None:
        for i, j in ((0, 0), (-1, 2), (0, 10), (True, 3), (3, False), ('1', 4), (1, 2.5)):
            with self.assertRaises(ValueError):
                lang.bodies('H', i, j)
        for form in (True, -1, 'T', 3, .1):
            with self.assertRaises(ValueError):
                lang.text(0, 1, form)
        with self.assertRaises(ValueError):
            lang.bodies('new', 0, 1)

    def test_pair_retrieval_unrelated_to_answers(self) -> None:
        raw = np.tile(np.eye(45, 512), (3, 1))
        self.assertEqual(enc.audit(raw)['strict_wins'], 45)
        raw[90:] = np.roll(raw[90:], 1, axis=0)
        self.assertEqual(enc.audit(raw)['hits'], 0)
        with self.assertRaises(ValueError):
            enc.audit(raw*2)

    def test_output_tables_preserve_third_token(self) -> None:
        ids = np.array([17, 42])
        dummy = dict(native=[1, 0, 0, 1, 1, 0], argmax=[42, 99, 17, 99, 42, 99],
                     delta=[-2, 1, 2, -2, -1, 2], analytic_delta=[-2, 1, 2, -2, -1, 2],
                     mass=[.4]*6)
        table = enc.outputs(dummy, ids, np.array([.1, -.1]))
        np.testing.assert_array_equal(table['forced'], [[-1, 1, 1], [-1, -1, 1]])
        np.testing.assert_array_equal(table['top_sign'], [[-1, 0, 1], [0, -1, 0]])
        np.testing.assert_array_equal(table['hit'], [[True, False, True], [False, True, False]])
        with self.assertRaises(ArithmeticError):
            enc.outputs(dummy, ids, np.array([-.1, .1]))
        for b in (np.nan, 1., -1.):
            with self.assertRaises(ValueError):
                enc.outputs(dummy, ids, np.array([b, -.1]))

    def test_frozen_report_geometry_and_native_ceiling(self) -> None:
        report = json.loads(enc.REPORT.read_text())
        self.assertEqual(report['text'], lang.corpus())
        self.assertEqual(report['pairs'], [list(pair) for pair in lang.PAIRS])
        self.assertEqual(report['residuals'], [-1, 0, 1])
        self.assertLess(report['max_abs_bias'], 1.)
        self.assertEqual(report['audit']['n'], 405)
        table = {k:np.asarray(v) for k, v in report['native'].items()}
        self.assertTrue(all(x.shape == (135, 3) for x in table.values()))
        self.assertTrue(((table['mass'] > 0) & (table['mass'] <= 1)).all())
        np.testing.assert_allclose(table['delta'], table['analytic'], rtol=0, atol=1e-3)
        bias = np.asarray(report['bias'])
        proxy = np.where(bias[:, None]+np.array([-1, 0, 1]) >= 0, 1, -1)
        np.testing.assert_array_equal(np.where(table['delta'] >= 0, 1, -1), proxy)
        np.testing.assert_array_equal(table['forced'], proxy)
        a, b = report['ids']
        top = table['top']
        np.testing.assert_array_equal(table['top_sign'], np.where(top == a, 1, np.where(top == b, -1, 0)))
        np.testing.assert_array_equal(table['hit'], np.isin(top, [a, b]))
        available = (top == a).any(1).astype(int)+(top == b).any(1).astype(int)
        np.testing.assert_array_equal(np.flatnonzero(available < 2), [2, 3, 4, 5, 8, 11, 13, 14])
        np.testing.assert_array_equal(available.reshape(3, 45).sum(1), [82, 90, 90])

    def test_local_cache_if_present(self) -> None:
        if not lang.CACHE.exists():
            self.skipTest('Local Qwen3 question cache absent')
        report = json.loads(enc.REPORT.read_text())
        bank = lang.questions()
        self.assertEqual(tuple(bank.keys()), lang.PAIRS)
        with np.load(lang.CACHE, allow_pickle=False) as cache:
            for k, pair in enumerate(lang.PAIRS):
                for f, q in enumerate(bank[pair]):
                    row = 45*f+k
                    np.testing.assert_array_equal(cache['cue'][row], q.cue)
                    self.assertAlmostEqual(q.bias*q.scale, cache['question'][row] @ cache['v'], places=11)
            for k, value in report['native'].items():
                np.testing.assert_array_equal(cache['native_'+k], value)
            audit = enc.audit(cache['cue'])
            np.testing.assert_allclose(audit['gap'], report['retrieval']['gap'], rtol=0, atol=1e-12)
            self.assertEqual(audit['winners'], report['retrieval']['winners'])


if __name__ == '__main__':
    unittest.main()
