"""No-checkpoint tests of E25 signatures, direction isolation and paired evaluation."""

from __future__ import annotations

from hashlib import sha256
from itertools import permutations
import json
import re
import unittest

import numpy as np
import torch

from experiments.lagoon_loop import PROMPTS, REFERENCE
from experiments.shoal_loop import LOCK, PLAN, corpus
from experiments.shoal_loop_geometry import diagnose, OUT as GEOMETRY
from experiments.shoal_loop_score import retrieval, retrieval_rows, two_examples, score, OUT as SCORE
from experiments.shoal_loop_views import (
    NULLS,
    OUT,
    PLAN as DIRECTION,
    RANK,
    VIEWS,
    calibration,
    directions,
    pool,
)
from mqr.studies.lagoon_loop import TEXTS as OLD
from mqr.studies.shoal_loop import TEXTS, TABLE, load, signature
from mqr.studies.shoal_loop_views import load as multi


class TestShoalLoop(unittest.TestCase):
    def test_corpus(self):
        self.assertEqual(signature(), LOCK)
        self.assertEqual(len(TEXTS), 16)
        self.assertEqual(len(set(corpus())), 128)
        self.assertTrue(all(len(g) == 8 for g in TEXTS))
        for g in TEXTS:
            for i, text in enumerate(g):
                self.assertEqual(bool(re.search(r'[\u4e00-\u9fff]', text)), bool(i % 2))
        self.assertEqual(len(set(NULLS)), 32)
        self.assertFalse(set(NULLS) & (set(corpus()) | {s for g in OLD for s in g}))

    def test_original_and_view_caches(self):
        saved = json.loads(TABLE.read_bytes())
        self.assertEqual(saved['plan'], sha256(PLAN.read_bytes()).hexdigest())
        self.assertEqual(tuple(saved['prompts']), PROMPTS)
        self.assertEqual(tuple(saved['reference']), REFERENCE)
        views = json.loads(OUT.read_bytes())
        self.assertEqual(tuple(views['prompts']), VIEWS)
        self.assertEqual(tuple(views['neutral']), NULLS)
        self.assertEqual(views['rank'], RANK)
        self.assertEqual(views['order'], corpus())
        self.assertEqual(views['plan'], sha256(DIRECTION.read_bytes()).hexdigest())
        self.assertGreater(views['singleton_cos'], 1 - 1.0e-8)
        for keys, n in ((load(), 128), (multi(), 208)):
            x = np.stack(list(keys.values()))
            self.assertEqual(x.shape, (n, 1024))
            np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, atol=1.0e-12, rtol=0)
        for matrix in views['grams'].values():
            arr = np.array(matrix)
            self.assertEqual(arr.shape, (128, 128))
            np.testing.assert_allclose(np.diag(arr), 1.0, atol=1.0e-12, rtol=0)
            np.testing.assert_allclose(arr, arr.T, atol=1.0e-12, rtol=0)
            self.assertGreater(np.linalg.eigvalsh(arr)[0], -1.0e-10)

    def test_fixed_projection_separates_rows(self):
        rng = torch.Generator().manual_seed(25250)
        ref = torch.randn(7, 32, 16, dtype=torch.float64, generator=rng)
        z = torch.randn(7, 4, 16, dtype=torch.float64, generator=rng)
        params = calibration(ref)
        _, basis = params
        _, v = directions(z, params)
        torch.testing.assert_close(
            v @ basis.mT, torch.zeros(7, 4, RANK, dtype=v.dtype), atol=1.0e-12, rtol=0
        )
        # An independent prompt calibration must be unaffected by other benchmark sentences.
        solo = pool(directions(z[:, :1], params)[1])
        torch.testing.assert_close(solo, pool(v)[:1], atol=1.0e-12, rtol=0)
        projected = pool(directions(z + 5 * basis[:, 2:3], params)[1])
        torch.testing.assert_close(projected, pool(v), atol=1.0e-12, rtol=0)
        with self.assertRaises(ValueError):
            calibration(ref, 16)

    def test_tie_expectations_by_exhaustion(self):
        scores = np.array([1.0, 1.0, 1.0, 0.0, 0.0])
        y = np.array([True, False, True, False, True])
        expected = []
        for group in permutations((0, 1, 2)):
            for tail in permutations((3, 4)):
                rel = y[list(group + tail)]
                p = np.cumsum(rel) / np.arange(1, 6)
                expected.append([p[rel].mean(), float(rel[0])])
        np.testing.assert_allclose(retrieval(scores, y), np.mean(expected, axis=0), rtol=0, atol=1.0e-14)
        with self.assertRaises(ValueError):
            retrieval(scores, np.zeros(5, dtype=bool))

    def test_nearest_excludes_self(self):
        gram = np.eye(16)
        texts = ['x'] * 16
        within = retrieval_rows(gram, texts, False)
        across = retrieval_rows(gram, texts, True)
        np.testing.assert_allclose(within[:, 1], 3 / 7)
        np.testing.assert_allclose(across[:, 1], 0.5)
        np.testing.assert_allclose(two_examples(gram, texts), 0.5)
        # Earlier support pairs point at orthogonal unit vectors.
        f = np.repeat(np.eye(2), 8, axis=0)
        np.testing.assert_allclose(two_examples(f @ f.T, texts), 1.0)

    def test_replay(self):
        recorded = json.loads(SCORE.read_bytes())
        replay = score()
        self.assertEqual(recorded['inputs'], replay['inputs'])
        for split, part in replay['results'].items():
            saved = recorded['results'][split]
            self.assertEqual(saved['multi_minus_e24'], part['multi_minus_e24'])
            for k, v in part['scores'].items():
                for m, s in v.items():
                    np.testing.assert_allclose(
                        saved['scores'][k][m]['values'], s['values'], atol=1.0e-12, rtol=0
                    )
        geo = diagnose()
        prior = json.loads(GEOMETRY.read_bytes())
        self.assertEqual(geo['score'], prior['score'])
        self.assertEqual(geo['changes'], prior['changes'])
        for k, v in geo['novel'].items():
            np.testing.assert_allclose(v['gap'], prior['novel'][k]['gap'], atol=1.0e-12, rtol=0)
            self.assertAlmostEqual(
                1 - v['errors'] / 64, recorded['results']['novel']['scores'][k]['cross_top']['mean']
            )


if __name__ == '__main__':
    unittest.main()
