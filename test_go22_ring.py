"""Causal recurrence, exact current normals and protected transactions for Go22."""

import cmath
import math
import unittest

import torch

from mqr.studies.go22_ring import DT, LINK, Guard, Student, features, observe, update
from mqr.studies.go22_stream import make_batch


def _recur(row: list[int], key: int, delay: int, offsets: list[float], keep: float) -> list:
    """Independent complex recurrence and analysis, reading public plies in order."""
    omega = [k * math.pi / 6 for k in (1, 3, 5)]
    states = [[0j] * 3 for _ in range(2)]
    for t in range(len(row) + delay):
        for state in states:
            for j in range(3):
                state[j] *= keep
        if t < 48 and t % 4 == 0:
            address = int(row[t] % 10 >= 5) ^ (key & 1)
            drive = (1 if row[t] >= 50 else -1) / math.sqrt(3)
            for j, angle in enumerate(omega):
                states[address][j] *= cmath.exp(1j * (angle + offsets[address]))
                states[address][j] += drive
    return [
        [
            sum((z * cmath.exp(-1j * angle * lag)).real for z, angle in zip(state, omega)) / math.sqrt(3)
            for lag in range(5, -1, -1)
        ]
        for state in states
    ]


class Go22RingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = make_batch(54321, 16)

    def test_actual_plies_match_fourier_unroll_at_nonzero_offsets(self):
        keys = torch.arange(16) % 4
        delay = torch.tensor([0, 3, 17, 64] * 4)
        view = observe(self.rows, keys, delay)
        theta = torch.tensor([0.081, -0.052], dtype=DT)
        for arm, keep in (("fixed", 1.0), ("decay", 0.97)):
            expected = [
                _recur(row, key, age, theta.tolist(), keep)
                for row, key, age in zip(self.rows.tolist(), keys.tolist(), delay.tolist())
            ]
            values, _ = features(view, theta, arm)
            torch.testing.assert_close(values, torch.tensor(expected, dtype=DT), rtol=0, atol=1e-13)
        for bad in (1.1, -1):
            with self.assertRaises(ValueError):
                observe(self.rows, keys, bad)
        malformed = keys.double()
        malformed[0] = 0.5
        with self.assertRaises(ValueError):
            observe(self.rows, malformed)

    def test_signed_visit_and_cross_address_interventions(self):
        # Quartet flips visit 2 of address 0 and visit 5 of address 1 independently.
        for arm in ("fixed", "compensated", "register"):
            model = Student(arm)
            model.weights[0, 1] = 1
            model.weights[1, 12 + 6 + 4] = 1
            for key, target in ((0, [-1, -1, 1, 1]), (2, [1, -1, -1, 1])):
                view = observe(self.rows, torch.full((16,), key), 64)
                result = model.evaluate(view)[0]
                torch.testing.assert_close(result, torch.tensor(target * 4, dtype=DT), rtol=0, atol=1e-13)

    def test_current_normals_include_recurrent_and_cross_terms(self):
        rng = torch.Generator().manual_seed(999)
        view = observe(self.rows, torch.arange(16) % 4, torch.arange(16))
        for arm in ("linked", "wide", "decay"):
            model = Student(arm)
            if arm == "linked":
                model.grow(2)
                model.grow(3)
            original = 0.1 * torch.randn(model.vector().shape, generator=rng, dtype=DT)
            model.install(original)
            # Check all recurrent coordinates individually, plus dense directions in all layers.
            theta_count = model.theta.numel()
            directions = torch.cat([
                torch.eye(len(original), dtype=DT)[-theta_count:],
                torch.randn((4, len(original)), generator=rng, dtype=DT),
            ])
            for cut in ([False, True] if arm == "linked" else [False]):
                _, normals, _ = model.evaluate(view, jac=True, cut=cut)
                self.assertTrue((normals[:, -theta_count:].abs().amax(0) > 1e-5).all())
                for direction in directions:
                    eps = 1e-6
                    model.install(original + eps * direction)
                    plus = model.evaluate(view, cut=cut)[0]
                    model.install(original - eps * direction)
                    minus = model.evaluate(view, cut=cut)[0]
                    model.install(original)
                    torch.testing.assert_close(
                        normals @ direction, (plus - minus) / (2 * eps), rtol=1e-8, atol=1e-9,
                    )

    def test_cut_and_private_slots(self):
        linked = Student("linked")
        linked.grow(2)
        linked.weights[0, 1] = 2
        linked.weights[1, 10] = -1
        view = observe(self.rows, torch.full((16,), 2))
        connected, jac, _ = linked.evaluate(view, jac=True)
        cut, isolated, _ = linked.evaluate(view, jac=True, cut=True)
        expected = 2 * math.sin(LINK) * view.signs[:, 0, 1] - math.cos(LINK) * view.signs[:, 1, 4]
        torch.testing.assert_close(connected, expected, rtol=0, atol=1e-13)
        torch.testing.assert_close(cut, -view.signs[:, 1, 4], rtol=0, atol=1e-13)
        self.assertTrue(jac[:, 4:52].any())
        self.assertFalse(isolated[:, 4:52].any())
        self.assertFalse(isolated[:, -4:-2].any())
        for arm in ("dynamic", "pool"):
            model = Student(arm)
            before = model.resident_bytes()
            model.grow(2)
            self.assertEqual(model.resident_bytes() > before, arm == "dynamic")
            model.weights[1, 9] = 1
            model.theta[1] = 0.1
            previous = model.evaluate(view)[0]
            model.grow(3)
            other = observe(self.rows, torch.full((16,), 3))
            result = update(model, other, other.signs[:, 0, 1], None)
            self.assertTrue(result["accepted"])
            self.assertTrue(torch.equal(previous, model.evaluate(view)[0]))

    def test_conflicting_updates_project_then_check_finite_margin(self):
        # One old example per independent quartet, balanced signs.
        groups = torch.arange(16)
        anchors = make_batch(12345, 64)[4 * groups + groups % 4]
        old = observe(anchors, torch.zeros(16, dtype=torch.long))
        current = observe(self.rows, torch.full((16,), 2))
        guard = Guard(old, old.signs[:, 0, 1], torch.full((16,), 0.35, dtype=DT))
        for arm in ("free", "veto", "guard"):
            model = Student(arm)
            model.weights[0, 1] = 1
            result = update(model, current, -current.signs[:, 0, 1], guard)
            self.assertEqual(result["correct"], 0)
            self.assertTrue(result["accepted"])
            self.assertEqual(model.version, 1)
            self.assertGreater(result["step"], 0)
            self.assertEqual(result["projected"], int(arm == "guard"))
            self.assertEqual(result["violations"] > 0, arm == "free")
            self.assertAlmostEqual(result["slack"], float(guard.slack(model).min()))
            if arm != "free":
                self.assertGreater(result["backtracks"], 0)
                self.assertGreaterEqual(float(guard.slack(model).min()), -1e-8)

    def test_finite_veto_rolls_back_and_bad_feedback_is_rejected(self):
        model = Student("veto")
        model.weights[0, 1] = 1
        view = observe(self.rows, torch.zeros(16, dtype=torch.long))
        y = view.signs[:, 0, 1]
        guard = Guard(view, y, torch.ones_like(y))
        previous = model.vector()
        rejected = update(model, view, -y, guard)
        self.assertFalse(rejected["accepted"])
        self.assertEqual(rejected["step"], 0)
        for n in (3, 5):
            with self.assertRaises(ValueError):
                update(model, view, -y, guard, (view.select(slice(n)), y[:n]))
        with self.assertRaises(ValueError):
            update(model, view, -y, guard, (view.select(slice(4)), torch.zeros_like(y[:4])))
        with self.assertRaises(ValueError):
            update(model, view, y * 0, guard)
        self.assertTrue(torch.equal(previous, model.vector()))
        self.assertEqual(model.version, 0)

    def test_anchor_labels_and_floors_cannot_broadcast(self):
        view = observe(self.rows, torch.zeros(16, dtype=torch.long))
        y = view.signs[:, 0, 1]
        floor = torch.full_like(y, 0.35)
        for labels, bounds in (
            (y[:, None], floor), (y, floor[:, None]), (y[:1], floor), (y, floor[:1]),
            (y * 0, floor), (y, floor * 0), (y, -floor),
        ):
            with self.assertRaises(ValueError):
                Guard(view, labels, bounds)
        with self.assertRaises(ValueError):
            Guard(view.select(slice(0)), y[:0], floor[:0])


if __name__ == "__main__":
    unittest.main()
