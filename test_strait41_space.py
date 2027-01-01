"""Offline tests for spatial training, causal cuts, and exact teacher comparisons."""
import unittest

import numpy as np
import torch

from analysis import strait41_score as score
from experiments import strait41_fit as fit
from mqr.studies.strait41_space import Spatial, SYMMETRY, adapt, cost, infer, transform


class SpatialTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1041)
        self.x = torch.randn(3, 3, 32, 10, 10)
        self.y = torch.randn(3, 3, 100)

    def test_channel_intervention(self) -> None:
        source = self.x.clone()
        static = adapt(self.x, 'static')
        cut = adapt(self.x, 'cut')
        self.assertTrue(torch.equal(static[:, :, 16:], source[:, :, :16]))
        self.assertEqual(float(cut[:, :, 16:].abs().max()), 0.)
        self.assertTrue(torch.equal(cut[:, :, :16], self.x[:, :, :16]))
        self.assertTrue(torch.equal(source, self.x))

    def test_causality(self) -> None:
        net = Spatial()
        first = net(self.x)
        self.x[0, 0] *= -5.
        second = net(self.x)
        torch.testing.assert_close(first[0, 1:], second[0, 1:], atol=0., rtol=0.)
        torch.testing.assert_close(first[1:], second[1:], atol=0., rtol=0.)
        self.assertGreater(float((first[0, 0]-second[0, 0]).abs().max().detach()), .001)
        loss = cost(second, self.y)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))

    def test_symmetry_alignment(self) -> None:
        net = Spatial()
        self.x[:, :, 0] = self.y.view(3, 3, 10, 10)
        self.assertEqual(len(np.unique(SYMMETRY, axis=0)), 8)
        original = infer(net, self.x)
        for p in torch.as_tensor(SYMMETRY):
            a,b = transform(self.x, self.y, p.expand(3, 100))
            self.assertTrue(torch.equal(b, a[:, :, 0].flatten(-2)))
            torch.testing.assert_close(original[..., p], infer(net, a), atol=1.e-6, rtol=1.e-5)

    def test_perfect_target(self) -> None:
        self.assertAlmostEqual(float(cost(self.y, self.y)), 0., places=7)
        delta = self.y.clone()
        delta[:, 0] += .3
        self.assertGreater(float(cost(delta, self.y)), float(cost(self.y+.1, self.y)))

    def test_teacher_and_ties(self) -> None:
        points = np.tile(np.arange(16)[::-1], (3,1))
        maps = np.zeros((3,3,100), dtype=np.int64)
        self.assertTrue(score.picks(score.fields(maps,points,True),points,True).all())
        maps[0,:,0] = [2, 5, 1]
        v = score.fields(maps,points,True)
        self.assertEqual(v[[0,3,6],0,-1].tolist(),[24,-36,12])
        np.testing.assert_array_equal(score.picks(v,points,True),
                                      score.picks(score.fields(maps/1.e6,points),points))

    def test_public_training_maps(self) -> None:
        import json
        data = json.loads(fit.data.TRAIN.read_bytes())['panels'][:3]
        x,y = fit.encode(data, check_fifo=True)
        for row in data:
            row['ownership'] = [[0]*100 for _ in range(3)]
        changed, zero = fit.encode(data)
        self.assertTrue(torch.equal(x, changed))
        self.assertFalse(torch.equal(y, zero))


if __name__ == '__main__':
    unittest.main()
