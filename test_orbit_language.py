"""Offline invariants for E10 prompt isolation and ternary native replay."""
import json
from unittest import TestCase, main

import numpy as np

from experiments import orbit_encode as enc
from experiments import orbit_native as native
from mqr.studies import orbit_language as lang
from mqr.studies import weave_language as previous
from mqr.studies.relay_language import lexemes


class OrbitLanguageTests(TestCase):
    def test_name_only_template_difference_and_disjoint_vocab(self) -> None:
        names = {s.lower() for s in lang.NAMES}
        self.assertEqual(len(names), 16)
        self.assertFalse(names.intersection(lexemes(' '.join(previous.corpus()))))
        self.assertEqual(len(set(lang.corpus())), 48)
        for f, form in enumerate(lang.FAMILIES):
            templates = set()
            for i, name in enumerate(lang.NAMES):
                text = lang.text(i, f)
                self.assertEqual(lexemes(text).count(name.lower()), 1)
                self.assertEqual(names.intersection(lexemes(text)), {name.lower()})
                self.assertEqual(text, lang.corpus()[16*f+i])
                templates.add(text.replace(name, 'X'))
            self.assertEqual(len(templates), 1)
        for i, name in enumerate(lang.NAMES):
            overlap = set(lexemes(lang.bodies('T', i))) & set(lexemes(lang.bodies('P', i)))
            self.assertEqual(overlap-{'by', 'and', 'black', 'white', 'do', 'the', 'rule'}, {name.lower()})

    def test_no_negative_or_boolean_indexes(self) -> None:
        for index in (-1, 16, True, .2):
            with self.assertRaises(ValueError):
                lang.text(index, 0)
        for form in (-1, 3, False, 'T'):
            with self.assertRaises(ValueError):
                lang.text(0, form)

    def test_cosine_control(self) -> None:
        raw = np.tile(np.eye(16, 512), (3, 1))
        self.assertEqual(enc.audit(raw)['strict_wins'], 16)
        raw[32:] = np.roll(raw[32:], 1, axis=0)
        self.assertEqual(enc.audit(raw)['hits'], 0)

    def test_local_cache_if_available(self) -> None:
        if not lang.CACHE.exists():
            self.skipTest('Optional local frozen Qwen cache absent')
        bank = lang.questions()
        with np.load(lang.CACHE, allow_pickle=False) as data:
            for i, forms in bank.items():
                for f, q in enumerate(forms):
                    np.testing.assert_array_equal(q.cue, data['cue'][i+16*f])
                    self.assertLess(abs(q.bias), 1.)
                    self.assertAlmostEqual(q.scale*q.bias, data['question'][i+16*f] @ data['v'], places=11)
            self.assertEqual(json.loads(enc.REPORT.read_text())['retrieval'], enc.audit(data['cue']))

    def test_complete_ternary_replay(self) -> None:
        n = native.ROWS
        rows = []
        for i in range(16):
            first = '+' if i % 2 else '-'
            rows.append(dict(truth='+-'*(n//2), end=['-'*n, '0'*n, '+'*n],
                             actions=['-'*n, first*n, '+'*n]))
        proxy = np.array([[-1, -1 if j % 2 else 1, 1] for j in range(48)]).ravel()
        # Deployed order reverses name order. Full vocabulary prefers a third token on zeros.
        lookup = dict(ids=[10, 11], forced=proxy, proxy=proxy,
                      native=dict(argmax=[11, 12, 10]*48, mass=[.9, .1, .9]*48))
        truth, totals = native.per_policy(np.arange(15, -1, -1), rows, lookup)
        self.assertEqual(truth.shape, (16, 512))
        np.testing.assert_array_equal(totals['forced'], np.full((16, 3), 256))
        np.testing.assert_array_equal(totals['exact'], np.tile([256, 0, 256], (16, 1)))
        summary = native.summaries({k:x[None] for k,x in totals.items()})
        self.assertEqual(summary['requires_bc']['rows_per_form'], 13*512)
        self.assertEqual(summary['meaningful']['forms']['P']['exact'], [0., 0., 0.])
        with self.assertRaises(ArithmeticError):
            native.per_policy(np.arange(16), rows, lookup)
        with self.assertRaises(ValueError):
            native.signs('0'*512)
        with self.assertRaises(ValueError):
            native.signs('+'*511, zero=True)

    def test_registered_omissions_count_as_failures(self) -> None:
        raw = np.full((2, 16, 3), 512)
        enrolled = np.ones((2, 16), dtype=bool)
        enrolled[0, 1] = False
        exact = raw.copy()
        exact[0, 3, 1] = 460
        exact[0, 4, 1] = 461
        exact[0, 2, 0] = 0
        exact[0, 5, 2] = 0
        compared = native.registered_scores(dict(forced=raw, exact=exact), enrolled)
        self.assertEqual(compared['total'], 26)
        self.assertEqual(compared['forced']['pass_count'], 25)
        self.assertEqual(compared['exact']['pass_count'], 24)

    def test_published_counts_if_available(self) -> None:
        if not native.OUT.exists():
            self.skipTest('No terminal report yet')
        report = json.loads(native.OUT.read_text())
        self.assertEqual(len(report['table']['proxy']), 144)
        self.assertEqual(report['table']['forced'], report['table']['proxy'])
        for arm in report['arms'].values():
            totals = {k:np.asarray(v) for k,v in arm['totals'].items()}
            self.assertEqual(totals['forced'].shape, (32, 16, 3))
            self.assertEqual(int(totals['mismatch'].sum()), 0)
            self.assertTrue((totals['exact'] <= totals['forced']).all())
            self.assertEqual(native.summaries(totals), arm['summary'])
            self.assertEqual(native.registered_scores(totals, np.asarray(arm['registered'])),
                             arm['registered_scores'])


if __name__ == '__main__':
    main()
