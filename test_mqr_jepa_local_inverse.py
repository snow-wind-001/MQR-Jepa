"""Data and slot isolation for online per-episode inverse control."""
import unittest

import torch

from mqr.jepa import local_inverse as local


class TestLocalInverse(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(55543)
        self.args = [torch.randn(*dims,generator=g,dtype=torch.float64) for dims in
                     ((9,2,11),(9,11),(9,2,5,11),(9,2,25,2))]
        self.ep = local.Episode(*self.args,1.1)

    def test_primal_formula(self):
        x,y = self.ep.data()
        lam = torch.arange(1,10,dtype=x.dtype)
        d = local.solve(x[:,0],y[:,0],self.ep.goal,lam)
        a = x[:,0].transpose(1,2)
        w = torch.linalg.solve(a@x[:,0]+lam[:,None,None]*torch.eye(11),a@y[:,0])
        torch.testing.assert_close(d,(self.ep.goal[:,None]@w)[:,0])

    def test_episode_isolation(self):
        result = local.plans(self.ep)
        alone = local.plans(local.Episode(*(v[1:2] for v in self.args),1.1))
        for key in ("requested","rank","physical"):
            torch.testing.assert_close(alone[key],result[key][:,1:2])
        for name in ("adaptive","swap","sum","endpoint","recurrent","opposite","half","action_matched"):
            i = local.MODES.index(name)
            self.assertTrue(torch.equal(result["rank"][i],result["rank"][1]))
            part = local.plans(self.ep,(name,))
            torch.testing.assert_close(part["physical"][0],result["physical"][i])

    def test_no_unused_forecast_leakage(self):
        for name,index in (("first",1),("second",0),("measured",0),("measured",1)):
            ref = local.plans(self.ep, (name,))
            p = self.ep.predicted.clone()
            p[:,index] *= -100.
            new = local.plans(local.Episode(*self.args[:2],p,self.ep.commands,1.1),(name,))
            for k in ("rank","requested","physical"):
                torch.testing.assert_close(ref[k],new[k])

    def test_first_ten_unchanged_and_bounded(self):
        result = local.plans(self.ep)
        baseline = self.ep.commands[:,1]
        self.assertTrue(torch.equal(result["physical"][0],baseline))
        self.assertTrue((result["physical"][:,:,:10]==baseline[:,:10]).all())
        self.assertLess(float((result["physical"]-baseline).norm(dim=3).max()),1.1+1.e-12)
        i = local.MODES.index("opposite")
        torch.testing.assert_close(result["requested"][1],-result["requested"][i])

    def test_stationary_and_shapes(self):
        idle = local.plans(local.Episode(*(v*0 for v in self.args),1.1))
        self.assertTrue((idle["physical"] == 0.).all())
        with self.assertRaises(ValueError):
            local.Episode(*self.args[:3],self.args[3][:,:,:24],1.)
        self.args[0][0,0,1] = float("nan")
        with self.assertRaises(ValueError):
            local.Episode(*self.args,1.)


if __name__ == "__main__":
    unittest.main()
