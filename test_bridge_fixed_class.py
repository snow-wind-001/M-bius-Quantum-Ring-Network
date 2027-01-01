"""Low-rank preconditioning identity and aggregation of incomplete prior depth."""
import unittest

import numpy as np

from experiments.bridge_fixed_class import Restricted
from experiments.bridge_online import ARMS, summarize, symbolic
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Student


class FixedClassTests(unittest.TestCase):
    def test_fold_unseen_inputs_and_update_kernel(self) -> None:
        rng = np.random.default_rng(2801)
        lm = symbolic()
        default = Student(lm)
        adapted = Restricted(lm)
        adapted.w[:] = rng.normal(size=adapted.w.shape)
        initial = adapted.w.copy()
        adapted.expand([rng.normal(size=40), rng.normal(size=40)])
        np.testing.assert_array_equal(adapted.folded(), initial)
        drill = Drill(3001)
        fit = drill.draw()
        state = adapted.state(fit)
        x = default.design(state)
        np.testing.assert_allclose(adapted.design(state), np.c_[x, x@adapted.L], atol=1e-12)
        y, c = labels(fit, 9), lm.query[9]
        # Compute M X^T as X^T + L(L^T X^T), without a dense 441 by 441 matrix.
        adj = x.T + adapted.L @ (adapted.L.T @ x.T)
        rhs = y - x @ initial @ c
        target = initial + np.outer(adj @ np.linalg.solve(x @ adj+.75*np.eye(16), rhs), c)
        adapted.feedback(state, 9, y)
        np.testing.assert_allclose(adapted.folded(), target, atol=1e-12)
        test = adapted.state(drill.draw())
        np.testing.assert_allclose(adapted.design(test) @ adapted.w,
                                   default.design(test) @ adapted.folded(), atol=1e-12)

    def test_aggregation_missing_prior_and_axis_pairing(self) -> None:
        rows = []
        for a in ARMS:
            for axis in (1, 0):
                for seed in (2, 1):
                    joint = None if a in ('fresh', 'one') else int(seed == 1)
                    metrics = dict(hit=1, wait=16, first_end=.875, old_drop=0, joint=joint, both_end=1)
                    rows.append(dict(seed=seed, axis=axis, arm=a, resources={}, metrics=metrics))
        report = summarize(rows)
        self.assertIsNone(report['arms']['one']['both_axes_joint'])
        self.assertIsNone(report['arms']['fresh']['joint_by_axis'])
        self.assertEqual(report['arms']['related']['both_axes_joint'], 1)
        self.assertEqual(report['arms']['related']['joint_by_axis'], [1, 1])
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1])


if __name__ == '__main__':
    unittest.main()
