"""Offline E9 corpus, cache and same-name retrieval checks. No checkpoint required."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.relay_language import PREFIX, SUFFIX
from experiments.weave_encode import REPORT, audit, sha256
from mqr.studies import weave_language as language


class WeaveLanguageTests(unittest.TestCase):
    def test_three_templates_only_differ_by_visible_name(self) -> None:
        self.assertEqual(language.FAMILIES, ('T', 'P', 'H'))
        self.assertEqual(len(set(language.NAMES)), 32)
        texts = language.corpus()
        self.assertEqual(len(set(texts)), 96)
        for f, family in enumerate(language.FAMILIES):
            patterns = set()
            for j, name in enumerate(language.NAMES):
                body = language.bodies(family, j)
                self.assertEqual(texts[32*f+j], PREFIX+body+SUFFIX)
                self.assertEqual(body.count(name), 1)
                self.assertIn('Black', body)
                self.assertIn('White', body)
                self.assertFalse(any(c.isdigit() for c in body))
                patterns.add(body.replace(name, '<name>'))
            self.assertEqual(len(patterns), 1)
        for family, index in (('X', 0), ('T', 32), ('H', -1), ('P', True), ('T', .1)):
            with self.assertRaises(ValueError):
                language.bodies(family, index)

    def test_cosine_observes_only_current_and_reference_vectors(self) -> None:
        x = np.eye(32)
        probe = np.roll(x, 1, axis=0)
        report = audit(np.vstack((x, -x, 2*probe)))
        self.assertEqual(report['hits'], 0)
        self.assertEqual(report['selected_nicks'], np.roll(np.arange(32), 1).tolist())
        report = audit(np.vstack((x, -x, x)))
        self.assertEqual(report['strict_wins'], 32)
        tied = audit(np.ones((96, 1)))
        self.assertEqual(tied['exact_ties'], 32)
        self.assertEqual(tied['strict_wins'], 0)

    def test_malformed_cache_fails_closed(self) -> None:
        fake = dict(text=np.asarray(language.corpus()), cue=np.eye(96, 512),
                    bias=np.arange(96), scale=np.ones(96))
        with patch.object(language.np, 'load') as read:
            read.return_value.__enter__.return_value = fake
            loaded = language.questions()
            self.assertEqual([q.bias for q in loaded[3]], [3., 35., 67.])
            fake['text'][1] = fake['text'][0]
            with self.assertRaises(ValueError):
                language.questions()

    def test_optional_local_archive(self) -> None:
        if not language.CACHE.exists() or not REPORT.exists():
            self.skipTest('Local feature bank not installed')
        report = json.loads(REPORT.read_text())
        self.assertEqual(report['cache'], sha256(language.CACHE))
        bank = language.questions()
        self.assertEqual(set(bank), set(range(32)))
        with np.load(language.CACHE, allow_pickle=False) as data:
            self.assertEqual(data['question'].shape, (96, 1024))
            self.assertEqual(data['cue'].shape, (96, 512))
            np.testing.assert_array_equal(data['token_ids'], [362, 425])
            self.assertEqual(audit(data['cue'])['selected_rows'], report['retrieval']['selected_rows'])
            scale = 6*np.sqrt((data['question'].astype(float)**2).mean(1)+data['eps'])
            np.testing.assert_allclose(scale, data['scale'], rtol=0, atol=1e-12)
            for index in range(96):
                f, nick = divmod(index, 32)
                q = bank[nick][f]
                np.testing.assert_array_equal(q.cue, data['cue'][index])
                self.assertAlmostEqual(q.bias*q.scale, data['question'][index] @ data['v'], places=10)


if __name__ == '__main__':
    unittest.main()
