"""E26 registration-only review and geometry of a shared receipt."""
import unittest

import numpy as np

from experiments.sounder_repeat import RegisteredReview


class ReviewBoundaries(unittest.TestCase):
    def test_new_key_cannot_stop_by_agreement(self):
        x = np.eye(3, 1024)
        for registered in range(4):
            model = RegisteredReview()
            for c, row in zip(model.channels[:registered], x):
                c.commit(c.prepare(row, 0))
            model.begin(x)
            model.mass.fill(.0002/511)
            model.mass[model.incumbent] = .9998
            for _ in range(3):
                model.pending = np.ones((8, 8, 8), dtype=bool), 1
                model.receipt(True)
            self.assertEqual(model.settled, registered == 3)
            self.assertEqual(model.reviewed, registered == 3)
            self.assertFalse(model.accepted)
            self.assertEqual(sum(len(c.labels) for c in model.channels), registered)

    def test_direction_and_between_memory_covariance(self):
        rng = np.random.default_rng(26451)
        p = rng.dirichlet(np.ones(512), size=4)
        w = rng.dirichlet(np.ones(4))
        mean = w @ p
        indicator = rng.integers(0, 2, 512).astype(float)
        direct = mean*(.06+.88*indicator)
        direct /= direct.sum()
        within = (w[:, None]*p*(indicator[None, :]-(p @ indicator)[:, None])).sum(0)
        between = (p-mean).T @ (w*((p-mean) @ indicator))
        self.assertGreater(np.linalg.norm(between), 1.e-6)
        self.assertGreaterEqual(indicator @ between, 0.)
        step = .88*(within+between)/(.06+.88*mean @ indicator)
        np.testing.assert_allclose(direct-mean, step, atol=1.e-16, rtol=0.)


if __name__ == '__main__':
    unittest.main()
