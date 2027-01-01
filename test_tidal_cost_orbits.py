"""Packed-vote reconstruction and policy-name regression checks."""
import unittest

import numpy as np

from experiments.tidal_cost_factor import LocalArchive
from mqr.studies.tidal_cost_isolate import table
from mqr.studies.tidal_cost_orbits import packed_table


class TestTidalCostOrbits(unittest.TestCase):
    def test_all_packed_votes(self):
        a, b, dense = table()
        x, y, compact = packed_table()
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(y, b)
        self.assertEqual(15, compact.values.shape[0])
        self.assertEqual(86398, x.nbytes+y.nbytes+compact.nbytes)
        for j, z in enumerate(dense):
            np.testing.assert_array_equal(z, compact[j])
            self.assertEqual(z[87], compact[j, 87])

    def test_policy_name_preserves_composition(self):
        trial = LocalArchive('reset', {'u': 0, 'v': 1})
        self.assertEqual('island', trial.policy)
        trial.activate('u')
        words, memory = trial.words, trial.memory
        trial.activate('v')
        self.assertIsNot(words, trial.words)
        self.assertIsNot(memory, trial.memory)
        trial.activate('u')
        self.assertIs(words, trial.words)
        self.assertIs(memory, trial.memory)


if __name__ == '__main__':
    unittest.main()
