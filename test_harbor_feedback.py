"""Synthetic E34b path tests. Never download a model or conversation."""
import unittest

import torch

from mqr.studies.harbor_feedback import Dialogues, decide, fit, means, predict, shift


class Toy:
    """A differentiable last-token computation with a nontrivial local Jacobian."""

    def __init__(self, x: torch.Tensor):
        self.x = x

    def forward(self, base, idx: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.x[idx] + dx)


class TestHarborFeedback(unittest.TestCase):
    def setUp(self) -> None:
        x = torch.randn((48, 8), generator=torch.Generator().manual_seed(34), dtype=torch.float64)
        self.e = Dialogues(torch.nn.Identity(), Toy(x), x.tanh(), torch.zeros_like(x),
                           torch.arange(48).view(12, 4))
        self.ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
        self.y = torch.tensor([[0, 1, 0, 1], [0, 1, 1, 0]])
        self.quiz = torch.tensor([[8, 9], [10, 11]])
        self.init = x.new_zeros(2, 11)

    def test_causal_feedback_and_cut(self) -> None:
        for mode in ('live', 'cut'):
            trace = []
            x = self.e.features(self.ids, self.init.clone().requires_grad_(), mode, trace)
            grad = torch.autograd.grad(x.sum(), trace, allow_unused=True)
            self.assertGreater(grad[2].norm().item(), 0.)
            for g in grad[:2]:
                if mode == 'live':
                    self.assertGreater(g.norm().item(), 0.)
                else:
                    self.assertIsNone(g)

    def test_cut_keeps_clean_history(self) -> None:
        def mode(name: str) -> torch.Tensor:
            return self.e.features(self.ids, self.init, name)

        before = [mode(name) for name in ('live', 'cut', 'mute')]
        # Disable only the very first record's earliest clean history vector.
        self.e.clean[0] = 0
        for name, old in zip(('live', 'cut', 'mute'), before):
            new = mode(name)
            self.assertEqual(torch.equal(new[0, 0], old[0, 0]), name == 'mute')
            torch.testing.assert_close(new[1], old[1])
            torch.testing.assert_close(new[0, 1:], old[0, 1:])

    def test_second_order_feedback_without_labels(self) -> None:
        def run(mode: str, pulse: float) -> torch.Tensor:
            return self.e.features(self.ids, self.init, mode, pulse=pulse)

        baseline = run('mute', 0.)
        torch.testing.assert_close(run('live', 0.), baseline)
        torch.testing.assert_close(run('cut', 0.), baseline)
        torch.testing.assert_close(self.e.features(self.ids, self.init, 'live'), run('live', .05))
        distances = []
        for pulse in (.001, .0005):
            live, cut = run('live', pulse), run('cut', pulse)
            distances.append(torch.stack(((live-cut).norm(), (cut-baseline).norm())))
        ratios = distances[0] / distances[1]
        torch.testing.assert_close(ratios, ratios.new_tensor([4., 2.]), rtol=.01, atol=0.)

    def test_leading_coefficient_on_smooth_turns(self) -> None:
        # Independent Taylor expansion at zero pulse. Here F = tanh, gain=1,
        # empty baseline=0 and all available clean lags have equal weight.
        def unit(t: torch.Tensor) -> torch.Tensor:
            return t / t.norm(dim=-1, keepdim=True)

        def derivative(t: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
            z = unit(t)
            return (dt - z*(z*dt).sum(dim=-1, keepdim=True))/t.norm(dim=-1, keepdim=True)

        x = self.e.part.x[self.e.rows[self.ids]]
        u = x.tanh()
        clean = unit(u)
        writes = []
        for i in (1, 2):
            q = unit(clean[:, :, :i].mean(dim=2))
            d = (1-u[:, :, i]**2)*x[:, :, i].norm(dim=-1, keepdim=True)*q
            writes.append(derivative(u[:, :, i], d))
        dq = derivative(clean[:, :, :3].mean(dim=2), sum(writes)/3)
        du = (1-u[:, :, 3]**2)*x[:, :, 3].norm(dim=-1, keepdim=True)*dq
        coeff = derivative(u[:, :, 3], du)

        def gap(a: float) -> torch.Tensor:
            live = self.e.features(self.ids, self.init, "live", pulse=a)
            cut = self.e.features(self.ids, self.init, "cut", pulse=a)
            return live-cut

        # Symmetrization removes the cubic remainder in this analytic toy model.
        a = 1.e-4
        observed = (gap(a)+gap(-a))/(2*a*a)
        torch.testing.assert_close(observed, coeff, atol=1.e-6, rtol=1.e-6)

    def test_rotation_preserves_slots_until_overwrite(self) -> None:
        h = torch.zeros(2, 3, 8)
        for i in range(4):
            h = shift(h, torch.full((2, 8), float(i)))
        torch.testing.assert_close(h[1, :, 2], torch.tensor([3., 2., 1.]))

    def test_students_and_quizzes_are_isolated(self) -> None:
        for mode in ('live', 'cut'):
            theta, _ = fit(self.e, self.ids, self.y, self.init, mode)
            self.assertGreater(theta.norm().item(), 0.)
            # Other student's labels become degenerate. No quiz representation can affect fit.
            self.e.clean[32:] *= -1
            changed = self.y.clone()
            changed[1] = 0
            check, _ = fit(self.e, self.ids, changed, self.init, mode)
            torch.testing.assert_close(theta[0], check[0], atol=1.e-14, rtol=0.)
            torch.testing.assert_close(check[1], self.init[1])
            acts, c, z = predict(self.e, self.ids, changed, self.quiz, check, mode)
            torch.testing.assert_close(acts, decide(z, c))
            torch.testing.assert_close(acts[1], torch.zeros(2, dtype=torch.long))

    def test_missing_class_means_zero_margin(self) -> None:
        z = self.e.features(self.ids, self.init, 'mute')
        c = means(z, torch.ones_like(self.y))
        torch.testing.assert_close(c, torch.zeros_like(c))


if __name__ == "__main__":
    unittest.main()
