"""Independent checks of training labels, permutation alignment and two-frame dependency."""
import unittest

import numpy as np
import torch

from analysis.strait41_score import fields, picks
from experiments.crossing42_fit import INVERSE, OPS
from mqr.studies.crossing42_rank import Comparison, field_gaps, objective, signs
from mqr.studies.strait41_space import Spatial, SYMMETRY, transform


class RankingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4241)
        data = np.random.default_rng(4241)
        self.points = torch.tensor(np.stack([data.permutation(100)[:16] for _ in range(8)]))
        self.raw = torch.randint(-20, 21, (8,3,100))
        self.raw[0] = 0
        self.ops = torch.tensor(OPS.reshape(300,100))

    def test_signs_match_exam_even_with_ties(self):
        signs0 = signs(self.raw,self.points,self.ops)
        exact = picks(fields(self.raw.numpy(),self.points.numpy(),True),self.points.numpy(),True)
        np.testing.assert_array_equal((signs0>0).numpy(), exact[3:].transpose(1,0,2).reshape(8,2,3,120))
        with self.assertRaises(ValueError):
            signs(self.raw.float(),self.points,self.ops)

    def test_point_order_follows_the_image(self):
        y = self.raw.double()
        _,t = transform(torch.zeros(8,3,32,10,10),y,torch.tensor(SYMMETRY))
        pts = torch.tensor(INVERSE).gather(-1,self.points)
        np.testing.assert_array_equal(field_gaps(y,self.points,self.ops.double()).numpy(),
                                      field_gaps(t,pts,self.ops.double()).numpy())

    def test_direct_history_has_no_sibling_input(self):
        inputs = torch.randn(2,3,32,10,10)
        for joint in (True,False):
            model = Comparison(joint)
            self.assertEqual(sum(p.numel() for p in model.parameters()),223473)
            y = model(inputs)
            z = inputs.clone()
            z[:,1] = 0.
            torch.testing.assert_close(model(z)[:,[0,2]],y[:,[0,2]])
            z = inputs.clone()
            z[:,0] = 0.
            dependent = not torch.equal(model(z)[:,1:],y[:,1:])
            self.assertEqual(dependent,joint)
            loss = objective(y,self.raw[:2].float()/20.,self.points[:2],
                             signs(self.raw[:2],self.points[:2],self.ops),self.ops.float()/12.)
            loss.backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_identity_to_existing_estimator(self):
        x = torch.randn(1,3,32,10,10)
        net, ref = Comparison(False),Spatial()
        ref.load_state_dict(net.state_dict())
        self.assertTrue(torch.equal(net(x),ref(x)))


if __name__ == '__main__':
    unittest.main()
