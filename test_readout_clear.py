"""Offline checks for the E4 adaptation. Requires no upstream archive or network."""
import itertools
import unittest

import numpy as np
import torch

from experiments import readout_clear as study
from experiments.readout_clear_report import ma_bounds


class ClearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_lengths_stripe_and_paired_targets(self) -> None:
        for band, (lo, hi) in enumerate(study.BANDS):
            cn, ma, pc, ep = study.exam(110, band)
            for words in (cn, ma, pc, ep):
                np.testing.assert_array_equal(words.length, np.repeat(np.arange(lo, hi + 1), 8))
                self.assertFalse(words.stripe[:, 0].any())
                np.testing.assert_array_equal(words.stripe.sum(1), words.length > 1)
                self.assertFalse(words.stripe[np.arange(hi) >= words.length[:, None]].any())
            for left, right in zip(pc.observed(), ep.observed()):
                np.testing.assert_array_equal(left, right)
            bit = pc.u >= 4
            np.testing.assert_array_equal(pc.y, bit.sum(1) % 2)
            np.testing.assert_array_equal(ep.y, bit[:, 0] ^ bit[np.arange(len(bit)), pc.length - 1])
            for x, length, y in zip(cn.u, cn.length, cn.y):
                self.assertEqual(y, sum(int(z) // 3 - 1 for z in x[:length]) % 5)
            for x, length, y in zip(ma.u, ma.length, ma.y):
                digits = [min(int(z) // 2, 2) if z < 6 else int(z) - 3 for z in x[:length:2]]
                ops = [int(z) // 3 for z in x[1:length:2]]
                terms = [digits[0]]
                for op, d in zip(ops, digits[1:]):
                    if op == 2:
                        terms[-1] *= d
                    else:
                        terms.append(d if op == 0 else -d)
                self.assertEqual(y, sum(terms) % 5)

    def test_mapped_modular_collision(self) -> None:
        # 1 + 2 - 3 and 1 - 2 + 3, with a visible but unscored trailing '*' at L=6.
        raw = np.array([[1, 5, 2, 6, 3, 7], [1, 6, 2, 5, 3, 7]])
        np.testing.assert_array_equal(study.arithmetic(raw, np.array([5, 6])), [0, 2])
        codes = np.array([[2, 0, 4, 3, 6], [2, 3, 4, 0, 6]])
        x = study.features(codes, np.zeros_like(codes), np.array([5, 5]))
        np.testing.assert_array_equal(x[0], x[1])

    def test_closed_form_matches_recurrence(self) -> None:
        words = study.stream(123, 0, 24)
        features = study.features(*words.observed())
        k = np.arange(1, 8)
        a, b = study.PAIRS
        for codes, length, x in zip(words.u, words.length, features):
            z = np.ones(21, dtype=np.complex128)
            s = np.ones(7)
            for u in codes[:length]:
                s *= 1 - 2 * (u >= k)
                z *= np.exp(2j * np.pi / 5 * (1 * (u >= b) - (u < a)))
                np.testing.assert_allclose(abs(z), 1, atol=2e-14, rtol=0)
            end = (1 - 2 * (codes[0] >= k)) * (1 - 2 * (u >= k))
            np.testing.assert_allclose(x, np.r_[s, end, z.real, z.imag], atol=2e-14, rtol=0)

    def test_nested_bound_and_exact_rotation_witnesses(self) -> None:
        for length in range(3, 9):
            bit = np.array(list(itertools.product([0, 1], repeat=length)))
            s = study.features(bit * 4, np.zeros_like(bit), np.full(len(bit), length))
            pc, ep = bit.sum(1) % 2, bit[:, 0] ^ bit[:, -1]
            np.testing.assert_array_equal(s[:, 3] < 0, pc)
            np.testing.assert_array_equal(s[:, 10] < 0, ep)
            self.assertEqual(((pc == 1) & (ep == 0)).sum(), len(bit) // 4)
            self.assertEqual(((pc == 0) & (ep == 1)).sum(), len(bit) // 4)
            score = 2 * pc + ep
            errors = ((score > 1.5) != pc).sum() + ((score > 2.5) != ep).sum()
            self.assertEqual(errors, len(bit) // 4)
            # The endpoint pair is independent from the middle parity.
            self.assertEqual((pc == ep).sum(), len(bit) // 2)
        i = int(np.flatnonzero((study.PAIRS.T == [3, 6]).all(1))[0])
        directions = np.exp(2j * np.pi / 5 * np.arange(5))
        cn = study.exam(415, 3)[0]
        x = study.features(*cn.observed())
        s = x[:, 14 + i] + 1j * x[:, 35 + i]
        np.testing.assert_array_equal((s[:, None] * directions.conj()).real.argmax(1), cn.y)

    def test_modular_swap_and_fourier_bounds(self) -> None:
        # Enumerate every expression of length five including randomizable code classes.
        rows = np.array(list(itertools.product(range(5), range(5, 8), range(5),
                                               range(5, 8), range(5))))
        active = (rows[:, 1] + rows[:, 3] == 11) & (rows[:, 2] != rows[:, 4])
        self.assertAlmostEqual(active.mean(), 8 / 45)
        sample = rows[active]
        lengths = np.full(len(sample), 5)
        changed = sample[:, [0, 3, 2, 1, 4]]
        y = study.arithmetic(sample, lengths)
        y2 = study.arithmetic(changed, lengths)
        self.assertTrue((y != y2).all())
        self.assertAlmostEqual(ma_bounds(5)[0], 41 / 45)
        for i in range(1, 5):
            angles = i * np.arange(1, 5) * 2 * np.pi / 5
            self.assertAlmostEqual(np.abs(np.cos(angles)).mean(), np.sqrt(5) / 4)
        # Verify the finite Fourier upper bound over all orientations and distances.
        for active_count in range(1, 6):
            signs = np.array(list(itertools.product([1, -1], repeat=active_count)))
            ds = np.array(list(itertools.product(range(1, 5), repeat=active_count)))
            outcomes = (ds @ signs.T) % 5
            mass = np.eye(5)[outcomes].mean(1).max(1)
            freqs = 2 * np.pi / 5 * np.arange(1, 5)
            terms = np.abs(np.cos(ds[:, :, None] * freqs)).prod(1)
            bound = (1 + terms.sum(1)) / 5
            self.assertTrue((mass <= bound + 1e-12).all())
            self.assertAlmostEqual(bound.mean(), (1 + 4 * (np.sqrt(5) / 4) ** active_count) / 5)
        self.assertAlmostEqual(min(ma_bounds(5000)), 1 / 5)

    def test_predictions_precede_labels_and_padding_is_inert(self) -> None:
        batches = [study.stream(897, t, 64) for t in range(4)]
        for mode in study.MODELS:
            flipped = [w.take(np.arange(64)) for w in batches]
            flipped[0].y[16:32] = (flipped[0].y[16:32] + 1) % 5
            _, left = study.teach(897, mode, batches, [0, 0], set())
            _, right = study.teach(897, mode, flipped, [0, 0], set())
            self.assertEqual(left['predictions'], right['predictions'])
        m = study.Student(100)
        words = batches[0]
        x, n = study.gru_inputs(words.observed())
        out = m(0, x, n)
        x[torch.arange(40) >= n[:, None]] = 3
        torch.testing.assert_close(m(0, x, n), out, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
