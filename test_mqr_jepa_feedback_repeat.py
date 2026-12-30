"""The second-stage estimand, signed pairing and split restrictions do not need an archive."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_feedback_repeat as review
from experiments import mqr_jepa_feedback_repeat as run


class FeedbackRepeat(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(len(run.FAMILY),14)
        self.assertIn(("frozen","late"),run.FAMILY)
        self.assertIn(("feedback","frozen"),run.FAMILY)
        self.assertIn(("feedback","direct"),run.FAMILY)
        self.assertIn(("feedback","key_swap"),run.FAMILY)
        self.assertEqual(len(set(run.FAMILY)),14)

    def test_unique_source_inference(self):
        ids = np.arange(100)
        ids[-1] = ids[0]
        x = np.zeros((3,100),int)
        y = x.copy()
        y[:,[0,-1]] = 1
        result = review.stats.comparison(y,x,ids,100)
        self.assertEqual(result["net"],6)
        self.assertEqual(result["saved"],6)
        self.assertEqual(result["signs"]["p"],1.)
        self.assertEqual(result["effects"]["origins"],99)

    def test_no_hidden_selection(self):
        with self.assertRaises(ValueError):
            run.origin("reserved/s0-e0",dict(group="reserved",weight=0,draw=0))
        with self.assertRaises(ValueError):
            run.origin("novel/s0-e0",dict(group="published",weight=0,draw=0))
        with self.assertRaises(ValueError):
            run.roots(-1)

    def test_both_halves_and_all_weights(self):
        v = dict(net=7,halves=[4,3],effects=dict(net=[2,2,3],interval=[.0001,.2]))
        self.assertTrue(review.repeat(dict(net=1),v))
        self.assertFalse(review.repeat(dict(net=0),v))
        for key, value in (("halves",[0,7]),("effects",dict(net=[4,3,0],interval=[.0001,.2])),
                           ("effects",dict(net=[1,3,3],interval=[0.,.2]))):
            self.assertFalse(review.repeat(dict(net=1),dict(v,**{key:value})))

    def test_missing_arm(self):
        with self.assertRaises(ValueError):
            review.contrasts({},np.arange(100))


if __name__=="__main__":
    unittest.main()
