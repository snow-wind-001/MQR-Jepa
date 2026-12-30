import unittest

import numpy as np
import torch

from analysis import mqr_jepa_object_predictions as audit

run,ref = audit.run,audit.ref


class TestObjectPredictions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1441)
        self.u = torch.randn(3,50,2,dtype=torch.float64)
        self.x = torch.randn(3,11,2,9,dtype=torch.float64)
        self.x[...,7:] = 1.
        self.x[:,:,1,4:6] = torch.tensor([1.,0.])
        self.z = torch.randn(3,5,192)
        self.path = torch.randn(3,5,5,192)
        self.motion = run.od.Motion(7.,.9)

    def arrays(self):
        return self.x.numpy(),self.u.numpy(),self.z.numpy(),self.path.numpy()

    def test_all_five_start_frames_match_each_training_time(self):
        self.x[1,3,1,8] = 0.
        a,s,dz,ok = run.causal_arrays(self.x[:,1:6],self.u,self.z,self.path,self.motion)
        expected = run.trained.windows(self.x,self.u,self.z,self.path,self.motion)
        for x,y in zip((a,s,dz,ok),(expected.path,expected.z0,expected.dz,expected.initial),strict=True):
            self.assertTrue(torch.equal(x,y))
        changed = self.u.clone()
        changed[:,30:] = changed[:,30:]+2.
        b = run.causal_arrays(self.x[:,1:6],changed,self.z,self.path,self.motion)[0]
        self.assertTrue(torch.equal(a[::5],b[::5]))
        self.assertFalse(torch.equal(a[4::5],b[4::5]))

    def test_independent_decoded_start_substitution_has_no_time_shift(self):
        replacements = self.x[:,1:6].clone()
        replacements[:,:,0,0] = torch.arange(15).reshape(3,5)*45.
        result = ref.assemble(*self.arrays(),[7.,.9],replacements.numpy())
        np.testing.assert_array_equal(result["initial"][:,0,0],np.arange(15)*45.)
        teacher = ref.assemble(*self.arrays(),[7.,.9])
        np.testing.assert_array_equal(teacher["truth"],result["truth"])
        a = run.causal_arrays(replacements,self.u,self.z,self.path,self.motion)[0]
        np.testing.assert_allclose(result["geometry"],a.numpy(),atol=1.e-6,rtol=2.e-7)
        with self.assertRaises(ValueError):
            ref.assemble(*self.arrays(),[7.,.9],self.x.numpy())

    def test_bad_history_transfers_all_five_windows_together(self):
        x = torch.randn(15,5,192)
        a = run.mismatched(x)
        self.assertTrue(torch.equal(a[:5],x[-5:]))
        self.assertTrue(torch.equal(a[5:],x[:-5]))
        with self.assertRaises(ValueError):
            run.mismatched(x[:5])

    def test_independent_forecast_all_interventions_and_corruption(self):
        nets = {k:run.od.ObjectDynamics(k,.814).eval() for k in run.od.MODES}
        with torch.no_grad():
            for n in nets.values():
                n.output.weight.normal_()
        nw = {k:run.fit.state(v) for k,v in nets.items()}
        x = run.causal_arrays(self.x[:,1:6],self.u,self.z,self.path,self.motion)
        idle = torch.randn_like(self.path)
        changes = run.od.increments(x[1],idle.flatten(0,1))
        submitted = run.propose(nets,x,changes)
        inputs = ref.assemble(*self.arrays(),[7.,.9])
        err,values = audit.reproduce(submitted,inputs,nw,idle.numpy())
        self.assertEqual(set(err),set(run.BRANCHES))
        self.assertIn("stationary",values)
        submitted["idle_states"][0,1,1] += .01
        with self.assertRaises(ValueError):
            audit.reproduce(submitted,inputs,nw,idle.numpy())

    def test_time_retrieval_ties_and_angle_circular_error(self):
        y = np.zeros((3,5,4))
        y[1,:,0] = np.arange(5)/8.
        y[2,:,2] = -1.+np.cos(np.deg2rad(179.))
        y[2,:,3] = np.sin(np.deg2rad(179.))
        p = y.copy()
        p[2,:,3] *= -1
        out = audit.evaluate(p,y,np.zeros_like(y))
        self.assertFalse(out["retrieval"][0].any())
        self.assertTrue(out["retrieval"][1].all())
        np.testing.assert_allclose(out["yaw"][2],2.)
        p[0,:,2] = -1.
        bad = audit.evaluate(p,y,np.zeros_like(y))
        self.assertTrue(bad["undefined"][0].all())
        self.assertTrue((bad["yaw"][0]==180.).all())

    def test_decoded_stationary_baseline_uses_its_own_camera(self):
        t = self.x[:,1].numpy()
        d = t.copy()
        d[:,1,0] += 16.
        v = ref.recenter(np.zeros((3,5,4)),d,t)
        np.testing.assert_allclose(v[...,0],1.)
        self.assertTrue(audit.evaluate(v,np.zeros_like(v),v)["tied"].all())

    def test_overlaps_are_clustered_and_absent_targets_excluded(self):
        x = np.full((15,5),3.)
        x[:5] = 12.
        ok = np.ones_like(x,dtype=bool)
        ok[1:5] = False
        ok[10:] = False
        grouped = audit.per_source(x,ok)
        self.assertTrue(np.isnan(grouped[2]).all())
        np.testing.assert_allclose(np.nanmean(grouped,0),7.5)
        y = np.zeros((15,5,4))
        y[:,3,1] = 5./16.
        items = {"ring":y,"stationary":np.zeros_like(y)}
        table,rows = audit.summary(items,y,ok)
        self.assertEqual(table["moving"]["sources"],[2]*5)
        self.assertEqual(table["moving"]["complete"],6)
        self.assertEqual(audit.paired([rows]*3)["all"]["stationary"]["mse"]["n"],2)

    def test_no_headroom_when_all_missing(self):
        y = np.zeros((10,5,4))
        values = {"ring":y,"stationary":y}
        summary,rows = audit.summary(values,y,np.zeros((10,5),bool))
        self.assertEqual(summary["all"]["methods"]["ring"]["mse"],[None]*5)
        self.assertIsNone(audit.paired([rows]*3)["moving"]["stationary"]["yaw"])


if __name__=="__main__":
    unittest.main()
