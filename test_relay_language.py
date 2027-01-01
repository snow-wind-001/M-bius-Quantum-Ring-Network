"""Network-free causal retrieval and question family checks."""
import unittest

import numpy as np

from experiments.relay_language import DEV, TEST, TRAIN, questions, retrieval
from mqr.studies.relay_language import Retrieval, combine, lexemes


class RelayLanguageTests(unittest.TestCase):
    def test_no_future_centering(self) -> None:
        rng = np.random.default_rng(1)
        x, y = rng.normal(size=(2, 40, 27))
        before = combine(x, y)
        x[12:] *= -20
        y[12:] *= -20
        after = combine(x, y)
        np.testing.assert_allclose(before[:12], after[:12], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(before, axis=1), 1., atol=1e-12)
        self.assertGreater(np.linalg.norm(before[12:] - after[12:]), 1.)

    def test_corpus_isolation(self) -> None:
        texts = [s for group in TRAIN + DEV + TEST for s in questions(group)]
        self.assertEqual(len(texts), 96)
        self.assertEqual(len(set(texts)), 96)
        for s in questions('H2'):
            self.assertFalse(set(lexemes(s)) & {'top', 'bottom', 'left', 'right', 'upper', 'lower'})

    def test_no_query_writes(self) -> None:
        memory = Retrieval()
        v = np.array([0., 1.])
        self.assertIsNone(memory.nearest(v))
        memory.remember(v)
        v[:] = [1., 0.]
        self.assertEqual(memory.nearest(v), 0)
        memory.remember(v)
        self.assertEqual(memory.nearest([0., 1.]), 0)
        self.assertEqual(memory.nearest([1., 0.]), 1)

    def test_retrieval_indexes_prior_vectors(self) -> None:
        x = np.tile(np.eye(12), (6, 1))
        result = retrieval(x, 3, list(range(12)))
        self.assertEqual(result['hits'], 36)
        x[36:] = np.roll(x[36:], 1, 1)
        self.assertEqual(retrieval(x, 3, list(range(12)))['hits'], 0)


if __name__ == '__main__':
    unittest.main()
