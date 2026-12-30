import unittest

import numpy as np
import torch

from experiments import mqr_jepa_object_fit as fit


class TestObjectLearning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(121)
        self.m = torch.randn(7,11,2,9,dtype=torch.float64)
        self.m[:,:,1,4:6] = torch.tensor([1.,0.])
        self.m[...,7:] = 1.
        self.u = torch.randn(7,50,2,dtype=torch.float64)
        self.z = torch.randn(7,5,192)
        self.pred = torch.randn(7,5,5,192)
        self.response = fit.od.Motion(2.,.4)

    def ingest(self):
        return fit.windows(self.m,self.u,self.z,self.pred,self.response)

    def test_each_window_starts_at_the_intended_time(self):
        x = self.ingest()
        self.assertEqual(x.path.shape,(35,5,22))
        for i in range(35):
            n,t = i//5,i%5+1
            pos = self.m[n,t,0,:2]-self.m[n,t,1,:2]
            self.assertTrue(torch.allclose(x.path[i,0,:2],(pos/32.).float()))
            v = self.u[n,5*t:5*t+25]
            end = pos+self.response.slope*v.sum(0)+.4*(self.u[n,5*t-1]-v[-1])
            torch.testing.assert_close(x.path[i,4,10:12],(end/32).float())
            expected = (self.m[n,t+5,1,:2]-self.m[n,t,1,:2])/16.
            torch.testing.assert_close(x.target[i,-1,:2],expected.float())
            torch.testing.assert_close(x.dz[i,0],self.pred[n,t-1,0]-self.z[n,t-1])

    def test_later_images_are_supervision_only(self):
        a = self.ingest()
        self.m[:,6:,:,:2] *= -1.
        b = self.ingest()
        torch.testing.assert_close(a.path,b.path)
        torch.testing.assert_close(a.dz,b.dz)
        self.assertFalse(torch.equal(a.target,b.target))

    def test_paired_orders_are_reproducible_disjoint_and_exclude_only_missing(self):
        ok = torch.ones(303,dtype=torch.bool)
        valid = torch.ones(303,5,dtype=torch.bool)
        ok[51] = valid[99] = False
        batch = fit.batches(ok,valid,42,False)
        again = fit.batches(ok,valid,42,False)
        self.assertEqual(len(batch),fit.EPOCHS*2)
        self.assertTrue(torch.equal(torch.cat(batch),torch.cat(again)))
        for epoch in range(fit.EPOCHS):
            idx = torch.cat(batch[2*epoch:2*epoch+2])
            np.testing.assert_array_equal(idx.sort().values.numpy(),np.delete(np.arange(303),[51,99]))

    def test_prediction_saved_before_optimizer_step_and_loss_uses_labels(self):
        x = self.ingest()
        held = fit.create(42,"ring",1.,"cpu")
        optimizer = torch.optim.AdamW(held.parameters(),lr=.002)
        initial = fit.digest(np.zeros((35,5,4),dtype=np.float32))
        report = fit.update(held,x,optimizer,True)
        self.assertEqual(report["submitted"],initial)
        self.assertGreater(report["norm"],0.)
        self.assertNotEqual(fit.update(held,x,optimizer,False)["submitted"],initial)

    def test_same_base_initialization_for_all_structural_controls(self):
        items = [fit.fit.hashes(fit.create(42,mode,.25,"cpu")) for mode in fit.od.MODES]
        for reader in items[1:]:
            for k in items[0].keys()-{"initial"}:
                self.assertEqual(reader[k],items[0][k])

    def test_visual_and_static_inputs_are_separable(self):
        samples = self.ingest()
        net = fit.create(42,"static",1.,"cpu")
        a = net(samples.path,samples.dz,start=samples.z0)
        b = net(samples.path,samples.dz*-1.,start=samples.z0)
        torch.testing.assert_close(a.q,b.q)
        self.assertFalse(torch.equal(a.q,net(samples.path,samples.dz,start=-samples.z0).q))
        with self.assertRaises(ValueError):
            net(samples.path,samples.dz)


if __name__=="__main__":
    unittest.main()
