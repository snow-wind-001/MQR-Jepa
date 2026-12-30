"""Independent histories, equivariance, stationary states, and matched-feedback tests."""
import unittest

import torch

from mqr.jepa import local_response as model


class TestResponse(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(29235)
        self.args = [torch.randn(*shape,generator=g,dtype=torch.float64) for shape in
                     ((8,2,16),(8,16),(8,2,5,16),(8,2,25,2))]
        self.e = model.Episode(*self.args,.75)

    def test_held_out_imagination(self):
        for part,j in (("first",1),("second",0)):
            clone = [v.clone() for v in self.args]
            clone[2][:,j] *= -99.
            for feedback in (False,True):
                cfg = model.Config(part,feedback)
                a = model.revision(self.e,cfg)
                b = model.revision(model.Episode(*clone,.75),cfg)
                torch.testing.assert_close(a,b)
        clone = [v.clone() for v in self.args]
        clone[0][:,0] += 5.
        clone[3][:,0] *= -10.
        e = model.Episode(*clone,.75)
        for key in ("second","response_second"):
            torch.testing.assert_close(model.revision(self.e,model.CONFIG[key]),model.revision(e,model.CONFIG[key]))

    def test_rotation_of_axes(self):
        x,u = self.e.data()
        q = self.e.goal
        r = torch.tensor([[.8,-.6],[.6,.8]],dtype=q.dtype)
        a = model.response(x[:,0],u[:,0],q)@r
        b = model.response(x[:,0],u[:,0]@r,q)
        torch.testing.assert_close(a,b)
        self.assertTrue((model.response(x[:,0]*0.,u[:,0],q)==0.).all())

    def test_no_cache_reuse(self):
        table = model.all_plans(self.e)
        for i,config in enumerate(model.CONFIG.values(),1):
            cmd = model.revision(self.e,config)
            torch.testing.assert_close(table["requested"][i],cmd[0])
            torch.testing.assert_close(table["rank"][i],cmd[1])
        item = model.all_plans(model.Episode(*(a[3:4] for a in self.args),.75))
        torch.testing.assert_close(item["physical"],table["physical"][:,3:4])
        self.assertLess((table["physical"]-self.e.commands[:,1]).norm(dim=-1).max(),.75000001)

    def test_bad_response(self):
        with self.assertRaises(ValueError):
            model.Config("first",endpoint_error=True)
        with self.assertRaises(ValueError):
            model.response(self.e.goal,self.e.commands[:,0],self.e.goal)


if __name__ == "__main__":
    unittest.main()
