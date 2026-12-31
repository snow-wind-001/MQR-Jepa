"""Separation of the support videos, paired forecasts, and the two-stage gate."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_window_screen as screen
from experiments import mqr_jepa_window_dev as dev


class FixedResidualTests(unittest.TestCase):
    def test_first_row_is_per_video_only(self):
        rows = np.array([[4,3],[1,4],[4,0],[2,1],[3,5]])
        np.testing.assert_array_equal(dev.first_per_video(rows,4),[0,1,3])
        rows[-1,0] = 4
        with self.assertRaises(ValueError):
            dev.first_per_video(rows,4)

    def test_restricted_interpolation(self):
        x = torch.arange(8.).reshape(2,4)
        self.assertEqual(dev.coefficient(x,x,x),0.)
        self.assertEqual(dev.coefficient(x,2*x,3*x),1.)
        self.assertEqual(dev.coefficient(x,2*x,.75*x),0.)
        self.assertEqual(dev.coefficient(x,2*x,1.25*x),.25)

    def test_ties_block_either_metric(self):
        for err,hit,eligible in ((.3,.6,True),(.4,.6,False),(.3,.5,False),(.45,.65,False)):
            test = dict(mse=err,retrieval=hit)
            comp = dict(mse=.4,retrieval=.5)
            self.assertEqual(dev.gate({"scores":{"ring":{"10":test},"base":{"10":comp}}}),eligible)

    def test_equal_seed_weight_with_all_arms(self):
        def seed(p):
            return {k:{str(L):dict(mse=.04 if k=="ring" else .06,
                                    retrieval=p if k=="ring" else .5,rank=36.,ratio=.9,correction=.1)
                       for L in (2,6,10)} for k in dev.train.MODES}
        rows = [seed(.3),seed(.5),seed(.7)]
        self.assertFalse(screen.combine(rows)["advance"])
        rows[0]=seed(.4)
        self.assertTrue(screen.combine(rows)["advance"])
        del rows[-1]["sum"]
        with self.assertRaises(ValueError):
            screen.combine(rows)


if __name__ == "__main__":
    unittest.main()
