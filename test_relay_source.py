"""No-network checks for E6 observable-source selection."""
import unittest

import numpy as np

from experiments.relay_source import (ALL, FIRST, TAGS, grouped, interval, observe,
                                      predict, schedules, students)
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.relay_student import Query, phase_states


class SourceGateTests(unittest.TestCase):
    def test_balance_and_perturbation(self) -> None:
        rng = np.random.default_rng(89)
        drill = Drill(131)
        event = rng.normal(size=(2, 100, 4))
        for n in (4, 8):
            table = schedules(rng, n, 8)
            for tag in range(1, n+1):
                pos = (np.vstack(table) == tag).argmax(1)
                np.testing.assert_array_equal(np.bincount(pos), np.full(n, 128//n))
            tags = table[0]
            moves = np.stack([grouped(drill.draw(), rng) for _ in range(n)], axis=1)
            states = observe(moves, tags, event)
            for tag in TAGS:
                pos = (tags == tag).argmax(1)
                truth = labels(moves[:, tag-1], 0)
                np.testing.assert_array_equal(np.bincount(pos, weights=truth), 0)
                selected = event[np.arange(4) % 2, moves[:, tag-1]]
                expected = phase_states(selected, (0,))[0]
                np.testing.assert_allclose(states[tag], expected, atol=1e-14)
            changed = moves.copy()
            changed[:, 1] = changed[:, 1, ::-1]
            alt = observe(changed, tags, event)
            np.testing.assert_array_equal(states[1], alt[1])
            self.assertFalse(np.allclose(states[ALL], alt[ALL]))
            first = event[np.arange(4) % 2, moves[np.arange(16), tags[:, 0]-1]]
            np.testing.assert_allclose(states[FIRST], phase_states(first, (0,))[0])

    def test_prequential_lock(self) -> None:
        rng = np.random.default_rng(104)
        model = students(5, 3)['learn']
        query = Query(np.array([1.]), .1, 1.)
        states = {tag: rng.normal(size=(16, 2, 5)) for tag in TAGS}
        y = np.tile([1, -1], 8)
        np.testing.assert_array_equal(predict(model, states, query), 1)
        self.assertEqual(model.search.seen, 0)
        model.learn(states, query, y)
        self.assertEqual(list(model.search.risk.values()), [16.]*4)
        for _ in range(3):
            model.learn(states, query, y)
        locked = model.search.selected
        self.assertEqual(model.search.probes, {})
        model.learn(states, query, -y)
        self.assertEqual(model.search.seen, 64)
        self.assertEqual(model.search.selected, locked)

    def test_stratified_intervals(self) -> None:
        np.testing.assert_array_equal(interval(np.tile([0., 1.], 16)), [.5]*3)


if __name__ == '__main__':
    unittest.main()
