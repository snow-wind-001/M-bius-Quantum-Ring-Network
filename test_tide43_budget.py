"""Check payment clocks independently of the number of offered actions."""
import unittest

import numpy as np

from analysis.tide43_budget import LIMIT, deadline


class TestDeadline(unittest.TestCase):
    def test_loss_after_initial_pass_counts_as_failure(self) -> None:
        first,stable = deadline(np.array([[LIMIT,0,0],[0,LIMIT,LIMIT-1],[0,0,0]]))
        np.testing.assert_array_equal(first,[0,1,3])
        np.testing.assert_array_equal(stable,[3,3,3])

    def test_early_stop_and_recovery(self) -> None:
        first,stable = deadline(np.array([[0,LIMIT,0,LIMIT,LIMIT],[0,LIMIT,LIMIT,LIMIT,LIMIT],
                                          [LIMIT]*5]))
        np.testing.assert_array_equal(first,[1,1,0])
        np.testing.assert_array_equal(stable,[3,1,0])


if __name__=='__main__':
    unittest.main()
