"""Offline checks of the JGDB study on synthetic positions only."""

import unittest

import numpy as np

from experiments.sail_go import (
    ARMS,
    SYMMETRIES,
    Arm,
    Position,
    basis,
    canonical_start,
    cyclic_step,
    observe,
    parse_prefix,
    predict,
    project,
    replay,
    ring_features,
    score,
    simulate,
    step_after_label,
)
from experiments.sail_go_extra import buy, guard, simulate_extra


class SailGoTest(unittest.TestCase):

    def test_main_line_reads_only_prefix_and_target(self) -> None:
        one = b"(;\nSZ[19]\nRE[W+R]\n;B[aa];W[ab];B[rr];W[qs])"
        other = one.replace(b"W+R", b"B+5.5").replace(b";W[qs]", b";W[]")
        self.assertEqual(parse_prefix(one, 2), (0, 19, 340))
        self.assertEqual(parse_prefix(one, 2), parse_prefix(other, 2))
        for bad in [b"SZ[9]", b"AB[pp]", b"HA[2]", b"PL[W]"]:
            with self.assertRaises(ValueError):
                parse_prefix(one.replace(b"SZ[19]", bad), 2)
        for bad in [b"B[]", b"B[tt]", b"W[aa]"]:
            with self.assertRaises(ValueError):
                parse_prefix(one.replace(b"B[rr]", bad), 2)

    def test_opening_dedup_all_symmetries(self) -> None:
        moves = tuple(range(32))
        for perm in SYMMETRIES:
            rotated = tuple(perm[list(moves[:24])]) + (290,)
            self.assertEqual(canonical_start(moves), canonical_start(rotated))
        self.assertNotEqual(canonical_start(moves), canonical_start(tuple(reversed(moves))))

    def test_all_legal_stones_and_no_pass(self) -> None:
        prefix = (1, 0, 19, 76, 38, 77)
        observed = observe(prefix)
        self.assertEqual(observed.legal.tolist(), replay(prefix).legal_moves(include_pass=False))
        self.assertEqual(observed.writes.shape, (len(observed.legal), len(prefix), 4))
        self.assertTrue(np.all(observed.encode(0)[:, -32:] == 0))

    def test_signed_shift_isometry_and_exact_readout(self) -> None:
        rng = np.random.default_rng(1703)
        writes = rng.standard_normal((9, 32, 4))
        state = rng.standard_normal((9, 8, 4))
        advanced = cyclic_step(state, np.zeros_like(state[:, 0]))
        np.testing.assert_allclose(np.linalg.norm(advanced, axis=1),
                                   np.linalg.norm(state, axis=1), atol=1e-13)
        for length in [1, 8, 32]:
            state.fill(0.)
            for write in writes[:, -length:].transpose(1, 0, 2):
                state = cyclic_step(state, write)
            np.testing.assert_allclose(state.reshape(9, -1), ring_features(writes, length),
                                       atol=1e-13, rtol=0)
        np.testing.assert_allclose(ring_features(writes[:, -8:], 8, False),
                                   ring_features(writes[:, -8:][:, ::-1], 8, False), atol=1e-13)
        self.assertFalse(np.allclose(ring_features(writes[:, -8:], 8),
                                     ring_features(writes[:, -8:][:, ::-1], 8)))

    def test_protected_gaps_after_preconditioning(self) -> None:
        rows = np.array([[1., 0., 1.], [-2., 0., -2.]])
        normal = basis(rows)
        change = project(np.array([1., 2., 3.]), normal, np.array([0., 2., 0.]))
        np.testing.assert_allclose(rows @ change, 0., atol=1e-12)
        self.assertAlmostEqual(change[1], 4.)

    def test_predictions_committed_before_advice(self) -> None:
        x = np.eye(3)
        initial = np.zeros(3)
        z = predict(x, initial)
        self.assertEqual(score(z, 2)[0], 1 / 3)
        delta = step_after_label(x, z, 2, np.empty((0, 3)), None)
        np.testing.assert_array_equal(initial, 0.)
        self.assertEqual(score(z, 2)[0], 1 / 3)
        self.assertEqual(score(predict(x, initial + delta), 2)[0], 1.)

    def test_winner_guard_reduces_or_rejects_step(self) -> None:
        current = np.array([0., 1.])
        anchors = [(np.eye(2), 1)]
        accepted, attempts = guard(current, np.array([1., -1.]), anchors)
        self.assertEqual(attempts, 2)
        np.testing.assert_allclose(accepted, [.25, .75])
        unchanged, attempts = guard(current, np.array([1024., 0.]), anchors)
        self.assertEqual(attempts, 9)
        np.testing.assert_array_equal(unchanged, current)

    def test_unbought_actions_never_affect_student(self) -> None:
        rng = np.random.default_rng(17032)
        stream = []
        for phase in range(3):
            rows = [(rng.normal(size=(13, 16)), i % 13) for i in range(20)]
            stream.append([rows[:16], rows[16:]])
        changed = [[[(x, y if buy(phase, i + 1, True) else (y + 5) % 13)
                     for i, (x, y) in enumerate(train)], check]
                   for phase, (train, check) in enumerate(stream)]
        original = simulate_extra(stream, True, "guard")
        alternative = simulate_extra(changed, True, "guard")
        self.assertEqual(original["paid"], 32)
        self.assertEqual(original["a_flips"] + original["b_flips"], 0)
        self.assertNotEqual(original.pop("live"), alternative.pop("live"))
        self.assertEqual(original, alternative)

    def test_holdout_labels_cannot_change_learning(self) -> None:
        rng = np.random.default_rng(17031)
        data = []
        for _ in range(3):
            rows = [(Position(np.arange(13), rng.normal(size=(13, 4)),
                              rng.normal(size=(13, 32, 4))), i % 13)
                    for i in range(20)]
            data.append([rows[:16], rows[16:]])
        tampered = [[train, [(p, (y + 2) % 13) for p, y in test]]
                    for train, test in data]
        for name in ["protected", "knowledge", "freeze"]:
            base = simulate(data, ARMS[name])
            changed = simulate(tampered, ARMS[name])
            self.assertEqual(base["paid"], 16 if name == "freeze" else 48)
            self.assertLess(base["max_gap_drift"], 1e-10)
            self.assertEqual(base["a_top_changes"], changed["a_top_changes"])
            for left, right in zip(base["phases"], changed["phases"]):
                self.assertEqual(left["online"], right["online"])
                self.assertEqual(left["path_length"], right["path_length"])
        reset = simulate(data, Arm(reset=True))
        cold = simulate(data[1:], Arm())
        self.assertEqual(reset["phases"][1]["online"], cold["phases"][0]["online"])


if __name__ == "__main__":
    unittest.main()

