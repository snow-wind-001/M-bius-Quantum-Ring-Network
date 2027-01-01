"""Count storage of bounded, fixed-noise preference posteriors."""
import unittest

import numpy as np

from mqr.studies.cove_pack import BYTES, freeze, thaw
from mqr.studies.cove_student import Lesson, UNIFORM, WIDTH, votes


class PackingTest(unittest.TestCase):
    def test_boundaries(self):
        n = np.arange(WIDTH) % 33
        b = freeze(5, 0, UNIFORM, n, 32)
        self.assertEqual(len(b), BYTES)
        self.assertEqual(thaw(b)[0], 5)
        with self.assertRaises(ValueError):
            thaw(b[:-1])
        with self.assertRaises(ValueError):
            freeze(0, 1, UNIFORM, n, 31)
        with self.assertRaises(ValueError):
            thaw(b[:2] + bytes([33]) + b[3:])

    def test_posterior_and_marginal(self):
        rng = np.random.default_rng(36299)
        pi = rng.dirichlet(np.ones(13))
        for axis in range(6):
            a = Lesson(axis, 5-axis, pi, True)
            counts = np.zeros(WIDTH, int)
            for j,x in enumerate(rng.normal(size=(32,12))):
                y = j%3 == 2
                counts += votes(x[None],axis).ravel() != y
                a.request(x)
                a.settle(y)
                b = freeze(axis, 5-axis, pi, counts, j+1)
                _, q = thaw(b)
                np.testing.assert_allclose(q, a.packet(), atol=1.e-12, rtol=1.e-13)


if __name__ == '__main__':
    unittest.main()
