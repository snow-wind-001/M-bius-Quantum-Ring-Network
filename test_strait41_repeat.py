"""Network-free fixtures for exact GTP readout, tie direction and clustered repeats."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.strait41_repeat import alignment, operators, paired, votes
from analysis.strait41_repeat_raw import parse, point


class RepeatTests(unittest.TestCase):
    def test_coordinates(self) -> None:
        self.assertEqual([point(p) for p in [0, 8, 9, 90, 99, 100]],
                         ['A10', 'J10', 'K10', 'A1', 'K1', 'pass'])
        with self.assertRaises(ValueError):
            point(-1)

    def test_text_precision(self) -> None:
        items = ['0.000000']*100
        items[7], items[83], items[96] = '-0.000001', '1.000000', '-0.378256'
        response = 'probabilities:\n0\nownership:\n' + '\n'.join(
            ' '.join(items[i:i+10]) for i in range(0, 100, 10))
        values = parse(response)
        self.assertEqual([values[i] for i in [7, 83, 96]], [-1, 1_000_000, -378256])
        for malformed in [response.replace('1.000000', '1.000001'),
                          response.replace('0.000000', '0.00000'), response[:-4]]:
            with self.assertRaises(ValueError):
                parse(malformed)

    def test_neighbors(self) -> None:
        fields = operators()
        self.assertTrue((fields.sum(-1) == 12).all())
        self.assertEqual(np.flatnonzero(fields[0, 1]).tolist(), [1, 10])
        self.assertEqual(np.flatnonzero(fields[21, 2]).tolist(), [10, 12, 30, 32])
        self.assertEqual(fields[21, 2, 30], 3)

    def test_temporal_gap_and_tie(self) -> None:
        menu = np.arange(16, dtype=np.int64)[None, ::-1]
        raw = np.zeros((1, 3, 100), np.int64)
        raw[0, :, 15] = [5, 7, 2]
        raw[0, :, 14] = [4, 2, 1]
        votes_raw, gaps = votes(raw, menu)
        # Right point 14 minus left point 15. For delay eight the tie favors 14.
        self.assertEqual(gaps[0, :, 0, 0].tolist(), [-12, 48, 0])
        self.assertEqual(votes_raw[0, :, 0, 0].tolist(), [False, True, True])
        with self.assertRaises(ValueError):
            votes(raw, np.zeros_like(menu))

    def test_opening_cluster(self) -> None:
        mask = np.ones((120, 3, 2), bool)
        change = np.zeros_like(mask)
        change[0] = True
        weights = np.zeros((2, 120), int)
        weights[0, 0], weights[1, 1] = 120, 120
        result = paired(mask, change, weights)
        self.assertAlmostEqual(result['rate'], 1/120)
        np.testing.assert_allclose(result['ci'], [.025, .975])
        self.assertIsNone(paired(~mask, change, weights)['rate'])

    def test_orientation(self) -> None:
        stones = np.zeros((1, 100), int)
        stones[0, [25, 32, 80]] = [1, -1, -1]
        scores = alignment(stones, stones * 1_000_000)
        self.assertEqual(scores['0'], 1.)
        self.assertLess(max(v for k, v in scores.items() if k != '0'), 1.)


if __name__ == '__main__':
    unittest.main()
