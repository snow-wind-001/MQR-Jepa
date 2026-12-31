"""Single-command clipping must not depend on the other four commands."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_video_last as review

run, vm = review.run, review.vm


class VideoLastTests(unittest.TestCase):
    def test_preceding_outlier_is_invisible(self):
        raw = torch.ones(4,5,10)
        raw[1,4,0] = 100.
        raw[2,4,8:] = 8.
        raw[3,4,8:] = 15.
        x = vm.Context(torch.zeros(4,192),torch.ones(4,5,394),
                       torch.ones(4,5,192),torch.zeros(4,5,12))
        s = vm.fit_scale(x,torch.ones(4,5,192))
        a = run.isolate(x,raw[:,4,8:],s)
        self.assertTrue(torch.equal(a.events[0],a.events[1]))
        self.assertEqual(int(a.events.count_nonzero()),8)
        self.assertTrue((a.events[2:,4,8:10] == 4.).all())
        self.assertFalse(a.world.any())
        stats = review.differences(raw.numpy(),1.,2)
        self.assertEqual(stats, {"block":[1,1],"one":[0,2],"different":[1,2]})
        with self.assertRaises(ValueError):
            run.isolate(x,raw[:,4],s)

    def test_manual_history_alignment(self):
        rng = np.random.default_rng(501)
        ids = np.arange(8).reshape(2,4)
        groups = np.array([0,1])
        order = np.array([[3,2,0,1],[1,2,3,0]])
        z = rng.normal(size=(8,11,192))
        y = z[:,6::2]-z[:,5:6]
        _,cmd = run.cross.pair.schedule(ids,order)
        out = review.evaluation(y[cmd],z,rng.normal(size=(3,2,192)),(ids,order,groups))
        for m in out.values():
            np.testing.assert_allclose(m["relative_mse"],0.,atol=1.e-25)
            np.testing.assert_allclose(m["interaction"],0.,atol=1.e-12)
            np.testing.assert_allclose(m["margin"],1.)


if __name__=="__main__":
    unittest.main()
