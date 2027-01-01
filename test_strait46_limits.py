"""Compare finite witnesses and exclusions with exhaustive output enumeration."""
from itertools import product
import unittest

import numpy as np

from analysis.strait46_certificate import majority, verify
from analysis.strait46_limits import bound, cover


class TestRetrievalLimits(unittest.TestCase):
    def test_every_certificate_is_sound(self):
        rng = np.random.default_rng(4661)
        for _ in range(50):
            targets = rng.random((4,7))<.5
            budget = int(rng.integers(0,5))
            decision = cover(targets,budget)
            if decision['status']=='unknown':
                continue
            possible = any((targets!=x).sum(1).max()<=budget for x in product((0,1),repeat=7))
            checked = verify(tuple(range(4)),decision,targets,budget)
            self.assertEqual(checked['status']=='yes',possible)

    def test_duplicate_lessons_are_counted(self):
        answers = np.array([[1,1,0,1,1],[0,0,1,0,0]],dtype=bool)
        cert = bound((0,0,1),lambda g:cover(answers[list(g)],1))
        self.assertEqual((cert['lower'],cert['upper']),(2,2))

    def test_majority_resolves_ties_and_exposes_a_boundary(self):
        rows = np.array([[1,1,0,1,1],[0,0,0,1,1]],dtype=bool)
        np.testing.assert_array_equal(majority(rows,1),rows[1])
        result = cover(rows,1)
        self.assertEqual(result['status'],'yes')
        self.assertEqual(result['errors'],[1,1])

    def test_cannot_claim_a_majority_is_universally_eligible(self):
        rows = np.array([[0,1,0,1],[1,0,1,0]],dtype=bool)
        with self.assertRaises(ValueError):
            verify((0,1),dict(status='unknown'),rows,1)
        with self.assertRaises(AssertionError):
            verify((0,1),dict(status='no',minimum=4,weights=[1,1]),rows,2)


if __name__=='__main__':
    unittest.main()
