"""Invariants for genuine conditional compute, finite rotations, and reversible online capacity."""

import copy
import unittest
from collections import Counter

import torch

from mqr.studies.go18_growth import FixedFloorsLearner, predict
from mqr.studies.go19_roles import WIDTH
from mqr.studies.go20_control import admissible, issue, online_phase, proposals, reserve
from mqr.studies.go20_ring import RoutedRingStudent, SelectiveGRU
from mqr.studies.go20_stream import Families, TRAIN, reveal


class RingLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        factory = Families(9001)
        cls.rows = [factory.make(TRAIN, task, "unit").reshape(-1, WIDTH) for task in "AD"]

    def test_real_dispatch_and_identity_birth(self):
        a, d = self.rows
        x = torch.cat((a, d))
        m = RoutedRingStudent(44)
        learner = FixedFloorsLearner(44, "single", model=m, history_steps=WIDTH)
        one = predict(m, x)
        issue(learner, 1)
        states = []
        hook = m.slots[1].write.register_forward_hook(lambda module, args, out: states.append(len(out)))
        meter = Counter()
        torch.testing.assert_close(predict(m, x, meter), one, atol=1e-6, rtol=0)
        self.assertEqual(states, [len(d)])
        self.assertEqual(meter["extra_histories"], len(d))
        m.dispatch.zero_()
        predict(m, x)
        self.assertEqual(states, [len(d)])
        hook.remove()

    def test_sleep_keeps_learned_moments_and_wakes_exactly(self):
        a, d = self.rows
        learner = FixedFloorsLearner(51, "single", model=RoutedRingStudent(51), history_steps=WIDTH)
        issue(learner, 1)
        learner.update(reveal(d), predict(learner.model, d), protect=False)
        m = learner.model
        before = predict(m, d)
        saved = copy.deepcopy(m.slots[1].state_dict())
        param = m.slots[1].read.weight
        momentum = learner.opt.state[param]["exp_avg"].clone()
        m.dispatch[1] = 0
        self.assertIn(("wake", 1), proposals(m, 1))
        m.dispatch[1] = 1
        torch.testing.assert_close(before, predict(m, d), atol=0, rtol=0)
        m.dispatch[1] = 0
        learner.update(reveal(a), predict(m, a), protect=False)
        for key, tensor in saved.items():
            self.assertTrue(torch.equal(tensor, learner.model.slots[1].state_dict()[key]))
        self.assertTrue(
            torch.equal(momentum, learner.opt.state[learner.model.slots[1].read.weight]["exp_avg"])
        )

    def test_second_allocation_and_pool_share_initial_function(self):
        a, d = self.rows
        old = FixedFloorsLearner(
            13, "single", model=RoutedRingStudent(13, angle_scope="ring"), history_steps=WIDTH
        )
        pool = copy.deepcopy(old)
        reserve(pool)
        for candidate in (old, pool):
            issue(candidate, 0, both=True)
            candidate.update(reveal(d), predict(candidate.model, d), protect=False)
            pre = predict(candidate.model, torch.cat((a, d)))
            issue(candidate, 1)
            self.assertEqual(candidate.model.dispatch.tolist(), [1, 2])
            torch.testing.assert_close(pre, predict(candidate.model, torch.cat((a, d))), atol=1e-6, rtol=0)
        torch.testing.assert_close(predict(old.model, d), predict(pool.model, d), atol=0, rtol=0)

    def test_context_reuse_can_still_grow_and_sleep_with_nonzero_angles(self):
        x = torch.cat(self.rows)
        model = RoutedRingStudent(8, angle_scope="residual")
        model.base_angles.copy_(torch.tensor([[0.2, -1.4], [-0.7, 0.8]]))
        learner = FixedFloorsLearner(8, "single", model=model, history_steps=WIDTH)
        single = predict(model, x)
        idx = issue(learner, 1, both=True)
        torch.testing.assert_close(predict(model, x), single, rtol=0, atol=1e-6)
        model.set_angle(idx + 1, 1, 1.4)
        learned = predict(model, x)
        self.assertGreater(float((learned - single).abs().max()), 1e-6)
        model.dispatch.zero_()
        torch.testing.assert_close(predict(model, x), single, rtol=0, atol=1e-6)
        model.dispatch.fill_(idx)
        torch.testing.assert_close(predict(model, x), learned, rtol=0, atol=1e-6)

    def test_selective_gru_executes_one_cell_per_observation(self):
        x = torch.cat(self.rows)
        model = SelectiveGRU(12)
        calls = Counter()

        def count(i):
            def capture(module, inputs, output):
                calls[i] += len(output)

            return capture

        hooks = [cell.register_forward_hook(count(i)) for i, cell in enumerate(model.cells)]
        meter = Counter()
        predict(model, x, meter)
        self.assertEqual(sum(calls.values()), len(x) * 10)
        self.assertEqual([calls[i] for i in (0, 1)], [meter["expert0_tokens"], meter["expert1_tokens"]])
        for hook in hooks:
            hook.remove()

    def test_external_feedback_follows_committed_stream_without_loading_future_windows(self):
        rows = self.rows[0]
        family = rows.reshape(4, 4, WIDTH)
        learner = FixedFloorsLearner(41, "single", model=RoutedRingStudent(41), history_steps=WIDTH)
        old = copy.deepcopy(learner)
        seen = []

        def windows():
            for j in range(4):
                self.assertEqual(len(seen), j)
                yield family

        def panels():
            self.assertEqual(len(seen), 4)
            return {key: family for key in ("first", "confirm", "old_a", "old_b")}

        def coach(moves, committed):
            self.assertEqual(committed.shape, (len(moves),))
            if not seen:
                torch.testing.assert_close(committed, predict(old.model, moves))
            seen.append(len(moves))
            return 1 - reveal(moves).labels

        _, _, receipt = online_phase(
            learner, old, windows(), panels, adaptive=False, eligible=False, feedback=coach
        )
        self.assertEqual(seen, [16] * 4 + [8] * 4)
        self.assertEqual(receipt["trace"][0]["labels"], (1 - reveal(rows).labels).tolist())

    def test_finite_rotation_conserves_joint_state_and_admission_requires_old_scores(self):
        model = RoutedRingStudent(9)
        gen = torch.Generator().manual_seed(103)
        u, v, drive = (torch.randn(12, 16, dtype=torch.float64, generator=gen) for _ in range(3))
        a, b = model.mix(u, v, drive)
        torch.testing.assert_close(a.square() + b.square(), u.square() + v.square(), atol=1e-12, rtol=0)

        def panel(n):
            return dict(loss=1 / n, hits=n, invariant_hits=n, flip_hits=n, accuracy=n / 8)

        ref = {k: panel(8) for k in ("old_a", "old_b")}
        base = dict(first=panel(4), confirm=panel(5), **ref)
        good = dict(first=panel(7), confirm=panel(7), **ref)
        floors = [dict(count=16, violations=0)] * 2
        self.assertTrue(admissible("grow", base, good, ref, floors)["passed"])
        bad = dict(good, old_a=panel(6))
        self.assertFalse(admissible("grow", base, bad, ref, floors)["passed"])
        self.assertFalse(admissible("wake", base, base, ref, floors)["passed"])
        self.assertTrue(admissible("sleep", base, base, ref, floors)["passed"])


if __name__ == "__main__":
    unittest.main()
