"""No evaluation files or EGL required for causal Reacher control invariants."""
from types import SimpleNamespace
import unittest

import numpy as np

from analysis import mqr_jepa_lewm_reacher as review
from experiments import mqr_jepa_lewm_reacher as run


class LeWMReacherTests(unittest.TestCase):
    def test_public_start_sampling(self):
        lengths = np.full(10000,201)
        e,t = np.divmod(np.arange(lengths.sum()),201)
        rows = run.partition(e,t,lengths)
        pool = np.flatnonzero(t<=175)
        baseline = np.sort(pool[np.random.default_rng(42).choice(len(pool)-1,50,replace=False)])
        np.testing.assert_array_equal(rows["public"][:,0],baseline)
        self.assertFalse(set(rows["dev"][:,1]).intersection(rows["public"][:,1]))

    def test_selection_is_blind(self):
        rng = np.random.default_rng(123226)
        x = dict(alive=np.ones((50,3),bool),sent=np.full((50,3,2),.2,"f"),
                 cameras=np.full((10,3,224,224,3),127,np.uint8),pixels=np.full((3,224,224,3),127,np.uint8))
        x["alive"][11:,1] = False
        for i,n in enumerate((3,2)):
            x[str(i)+"_command"] = rng.normal(size=(n,5,10)).astype("f")
            x[str(i)+"_path"] = rng.normal(size=(n,7,192)).astype("f")
        identity = SimpleNamespace(inverse_transform=lambda a:a)
        ids,b = run.accessible(x,identity)
        np.testing.assert_array_equal(ids,[0,2])
        x["0_path"][:,[0,6]] = np.nan
        x["1_path"][:,0] = np.nan
        x["1_path"][:,2:] = np.nan
        x["sent"][25:] = np.nan
        x["cameras"][:4] = 0
        x["pixels"][1] = 0
        _,after = run.accessible(x,identity)
        self.assertFalse(after["previous"].any())
        for key in b:
            np.testing.assert_array_equal(b[key],after[key])

    def test_feedback_and_signed_negative_control(self):
        rng = np.random.default_rng(6111)
        rgb = np.zeros((2,224,224,3),np.uint8)
        rgb[:,110:118,65:118,0] = 255
        def x(*dims):
            return rng.normal(size=(2,*dims)).astype("f")
        a = dict(start=x(192),measured=x(192),before=rgb,after=rgb.copy(),previous=np.zeros((2,5,2),"f"),
                 first=x(25,2),normalized=x(5,10),pred=x(4,192),queue=x(25,2))
        f = run.correction(a,"cpu")
        self.assertLess(review.rebuild(a,f),2.e-7)
        p = dict(zip(run.NAMES,f["queues"],strict=True))
        np.testing.assert_array_equal(p["cleared"],p["original"])
        np.testing.assert_allclose(p["opposite"]+p["ring"],2*p["original"],atol=4.e-7)
        self.assertTrue(np.any(p["recent"]!=p["original"]))

    def test_all_early_terminations(self):
        active, z = run.accessible(dict(alive=np.zeros((20,2),bool)),None)
        self.assertEqual(len(active),0)
        self.assertEqual(run.correction(z,"cpu")["queues"].shape,(len(run.NAMES),0,25,2))


if __name__=="__main__":
    unittest.main()
