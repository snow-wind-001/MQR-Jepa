import unittest

import numpy as np
import torch

from analysis import mqr_jepa_patch_measure as audit
from experiments import mqr_jepa_patch_measure as run


class TestSpatialMeasurement(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(43)
        torch.manual_seed(857)

    def test_submission_preserves_patch_and_channel_layout(self):
        net = run.rp.RegionDecoder().eval()
        values = self.rng.normal(size=(2,2,256,192)).astype(np.float16)
        expected = net.masks(torch.from_numpy(values.reshape(-1,256,192)))
        packed = run.submit(net,values,"own","cpu")
        np.testing.assert_array_equal(audit.targets.decode(packed).reshape(*expected.shape), expected.numpy())
        reverse = run.submit(net,values,"reverse","cpu")
        np.testing.assert_array_equal(reverse,packed[:,:,::-1])
        mean = run.submit(net,values,"average","cpu")
        self.assertTrue((mean == mean[:,:,:1]).all())
        with self.assertRaises(ValueError):
            run.submit(net,values.astype(np.float32),"own","cpu")

    def test_paired_channel_change_must_preserve_targets(self):
        x = np.zeros((2,224,224,3),dtype=np.uint8)
        colors = np.array([[12,212,100],[202,61,31]])
        x[:,10:21,20:32] = colors[0]
        x[:,87:98,87:98] = colors[1]
        x[:,87:98,110:121] = colors[1]
        for rule in run.teacher.RULES:
            raw = np.stack([audit.manual.visual(frame,colors,rule) for frame in x])
            packed = run.teacher.pack(raw)
            audit.recolored(x,colors,rule,packed)
            packed[1,22,0] ^= 1
            with self.assertRaises(ValueError):
                audit.recolored(x,colors,rule,packed)

    def test_both_empty_is_not_perfect_and_wrong_area_is_invalid(self):
        a = np.zeros((2,3,2,4,4),bool)
        b = a.copy()
        a[0,0,0,0,:] = True
        b[0,0,0,0,:2] = True
        a[0,1,0,2,1] = True
        counts = audit.iou_counts(a,b)
        row = audit.visibility(counts)
        self.assertEqual(row["pusher"],dict(iou=.25,empty=4,frames=6,predicted=2,truth=1))
        self.assertIsNone(row["object"]["iou"])
        counts[0,0,0,0] += 1
        with self.assertRaises(ValueError):
            audit.visibility(counts)

    def test_components_are_applied_to_same_submitted_mask(self):
        x = np.zeros((1,2,224,224),bool)
        x[0,1,14:30,30:65] = True
        x[0,1,39:61,38:44] = True
        z = run.teacher.pack(x)[:,None]
        out = audit.connected(z,z,"union",True)
        self.assertEqual(out["features"][0,0,1,2],x.sum())
        self.assertEqual(out["alternative"][0,0,1,2],16*35)
        self.assertAlmostEqual(np.linalg.norm(out["features"][0,0,1,4:6]),1.)
        self.assertEqual(out["features"][0,0,0,7],0.)
        self.assertEqual(audit.visibility(out["iou"])["object"]["iou"],1.)

    def test_offset_pose_uses_fitted_coordinates_and_requires_yaw(self):
        state = self.rng.normal(size=(8,3,7))
        u = audit.probe.axes(state)
        x = np.zeros((8,3,2,9))
        x[:,:,0,:2] = u[:,:,:2]
        x[:,:,1,:2] = u[:,:,2:4]+3*u[:,:,4:6]
        x[:,:,1,4:6] = u[:,:,4:6]
        x[...,7:] = 1.
        y = x[:2].copy()
        y[0,0,1,8] = 0
        pred,visible,n = audit.positions(x,state,y,True)
        np.testing.assert_allclose(pred,u[:2],atol=1.e-12)
        self.assertEqual(n,[24,24,24])
        self.assertFalse(visible[0,0,1:].any())
        errors = audit.probe.errors(pred,u[:2],visible)
        self.assertEqual(audit.statistics(errors,visible)["joint"],5)
        x[...,8] = 0.
        _,missing,_ = audit.positions(x,state,y,False)
        self.assertTrue(missing[:,:,:2].all())
        self.assertFalse(missing[...,2].any())

    def test_wrapped_motion_and_first_missing_endpoint(self):
        x = np.zeros((2,11,6))
        angle = np.deg2rad([179,-179,174])
        x[:,::5,4] = np.cos(angle)
        x[:,::5,5] = np.sin(angle)
        x[:,::5,3] = [0.,3.,5.]
        delta = audit.changes(x)
        np.testing.assert_allclose(delta[0,:,3],[3.,2.])
        np.testing.assert_allclose(np.rad2deg(np.arctan2(delta[0,:,5],delta[0,:,4])),[2.,-7.])
        valid = np.ones((2,11,3),bool)
        valid[0,0,1] = False
        report,_,_ = audit.motion(x,x,valid)
        self.assertEqual(report["first"]["joint"],1)
        self.assertEqual(report["second"]["joint"],2)

    def test_cluster_contrast_keeps_weight_and_image_pairing(self):
        contrast = audit.contrast(np.array([[1.,-1.],[-1.,1.],[0.,0.]]))
        self.assertEqual(contrast["interval"],[0.,0.])
        self.assertEqual(contrast["p"],1.)
        self.assertEqual(contrast["n"],2)


if __name__ == "__main__":
    unittest.main()
