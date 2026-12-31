"""Check causal one-segment least squares and exact error accounting without downloads."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_gain as check
from mqr.jepa.contact_gain import apply_gain, fit


class GainTests(unittest.TestCase):
    def test_sign_clipping_and_no_evidence(self):
        p = torch.tensor([[1.,0.], [0.,1.], [0.,0.], [1.,1.], [1.,0.]], dtype=torch.float64)
        y = torch.tensor([[4.,0.], [0.,-2.], [3.,1.], [0.,0.], [1.125,4.]], dtype=p.dtype)
        valid = torch.tensor([True, True, True, False, True])
        g = fit(p,y,valid)
        np.testing.assert_allclose(g, [1.5,.5,1.,1.,1.+1./9], atol=1.e-14, rtol=0)
        self.assertEqual(float(fit(p,y,~torch.ones_like(valid),pooled=True)),1.)

    def test_future_isolation_and_translation_derivative(self):
        rng = np.random.default_rng(6544)
        p,y = [torch.tensor(rng.normal(size=(5,2))) for _ in range(2)]
        valid = torch.ones(5,dtype=torch.bool)
        g = fit(p,y,valid)
        q = torch.tensor(rng.normal(size=(5,5,4)),requires_grad=True)
        a = apply_gain(q,g)
        np.testing.assert_array_equal(a[:,:,2:].detach(), q[:,:,2:].detach())
        a.sum().backward()
        np.testing.assert_allclose(q.grad[:,:,0], g[:,None].expand(-1,5), atol=1.e-13)
        self.assertTrue(torch.equal(q.grad[:,:,3],torch.ones_like(q.grad[:,:,3])))
        y[2] *= -5.
        self.assertTrue(torch.equal(g[:2],fit(p,y,valid)[:2]))
        with self.assertRaises(ValueError):
            apply_gain(q,g+1.1)

    def test_mismatch_and_invalid_rows(self):
        rng = np.random.default_rng(35096)
        p,y = (rng.normal(size=(7,2)) for _ in range(2))
        valid = np.array([1,1,0,0,1,1,1],bool)
        ref = (p,y,valid)
        batch = tuple(torch.tensor(a) for a in ref)
        x = dict(q=rng.normal(size=(7,5,4)),additive=rng.normal(size=(7,5,4)))
        actual = check.run.propose(batch,[batch],x)
        self.assertLess(check.validate(x,ref,[ref],actual),1.e-13)
        np.testing.assert_array_equal(actual["predictions"][~valid,0], x["q"][~valid])
        actual["wrong"][0] += .01
        with self.assertRaises(ValueError):
            check.validate(x,ref,[ref],actual)


if __name__ == "__main__":
    unittest.main()
