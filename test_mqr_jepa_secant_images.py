"""Do not conflate a legitimately black observation with a non-existent picture."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_secant_images as ref
from experiments import mqr_jepa_secant_images as run


def frames() -> tuple:
    actual = np.zeros((1,224,224,3),np.uint8)
    valid = np.zeros((1,5,4),bool)
    valid[0,1,:2] = True
    valid[0,3,0] = True
    x = np.zeros((*valid.shape,224,224,3),np.uint8)
    x[0,1,0] = 43
    x[0,3,0] = 43
    return actual,x,valid


class Sensors(unittest.TestCase):
    def test_positions(self):
        raw = frames()
        x,i = run.frame_list(*raw)
        self.assertTrue(np.array_equal(x,ref.restore(raw,i)))
        self.assertEqual(i.tolist(),[0,1,0,1])
        c = np.ones((2,192),np.float32)
        c[1] *= 2
        start,observed = run.expand(c,i,raw[-1])
        self.assertTrue(np.array_equal(start[0],c[0]))
        self.assertTrue(np.array_equal(observed[raw[-1]],c[[1,0,1]]))
        self.assertFalse(observed[~raw[-1]].any())

    def test_early_stop(self):
        a,x,m = frames()
        m[:]=False
        x[:]=0
        v,i = run.frame_list(a,x,m)
        self.assertEqual(len(v),1)
        self.assertTrue(np.array_equal(v,ref.restore((a,x,m),i)))
        m[0,0,-1]=True
        with self.assertRaises(ValueError):
            run.frame_list(a,x,m)

    def test_swapped_frame_and_unobserved_slot(self):
        raw = frames()
        _,ix = run.frame_list(*raw)
        ix[-1]=0
        with self.assertRaises(ValueError):
            ref.restore(raw,ix)
        raw[1][0,0,-1,0,0,0]=1
        with self.assertRaises(ValueError):
            run.frame_list(*raw)

    def test_nan_code(self):
        raw = frames()
        x,i = run.frame_list(*raw)
        with self.assertRaises(ValueError):
            run.expand(np.full((len(x),192),np.nan,np.float32),i,raw[-1])


if __name__=="__main__":
    unittest.main()
