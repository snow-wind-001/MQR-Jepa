import unittest

import numpy as np
import torch

from analysis import mqr_jepa_object_gradient as audit


class TestObjectGradient(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(515)
        self.frames = rng.normal(size=(5,11,2,9))
        self.frames[...,7:] = 1.
        self.frames[:,:,1,4:6] = [.6,.8]
        self.data = (self.frames[:,1],self.frames[:,6],rng.normal(size=(5,2)),
                     rng.normal(size=(5,25,2)),rng.normal(size=(5,192)),rng.normal(size=(5,5,192)))
        self.response = audit.cp.od.Motion(17.,4.)

    def test_first_valid_pair_per_source(self):
        self.frames[0,...,7:] = 0.
        self.frames[1,6,1,8] = 0.
        i,j = audit.select(self.frames,3)
        np.testing.assert_array_equal(i,[1,2,3])
        np.testing.assert_array_equal(j,[2,1,1])
        with self.assertRaises(ValueError):
            audit.select(self.frames,5)

    def test_basis_is_rank_six_with_both_endpoint_constraints(self):
        x = audit.columns()
        np.testing.assert_array_equal(x.sum(1),np.zeros((8,2)))
        self.assertFalse(x[:,20:].any())
        self.assertEqual(np.linalg.matrix_rank(x.reshape(8,-1)),6)

    def test_every_model_and_intervention_under_missing_targets(self):
        self.frames[1,6,0,7] = 0.
        torch.manual_seed(4401)
        for mode,method in audit.METHODS.values():
            net = audit.cp.od.ObjectDynamics(mode,.9).double().eval()
            with torch.no_grad():
                net.output.weight.normal_(std=.1)
            weights = audit.study.fit.state(net)
            expected = audit.reference(weights,mode,method,self.data,[17.,4.],.15)
            actual = audit.cp.linearize(net,*(torch.from_numpy(a) for a in self.data),self.response,.15,method)
            result = audit.assess(actual,expected,mode,method,True)
            self.assertGreaterEqual(result["ranks"][0],1)
            self.assertLess(result["max_error"]["jacobian"]["relative"],1.e-8)

    def test_silent_column_sign_change_fails(self):
        x = torch.ones(2,4,dtype=torch.double)
        j = torch.ones(2,4,8,dtype=torch.double)
        p = audit.cp.Linearization(x,j,x,torch.ones(2,dtype=torch.bool))
        reference = tuple(v.numpy().copy() for v in p)
        j[:,0,0].neg_()
        with self.assertRaises(ValueError):
            audit.assess(p,reference,"ring","keep",True)


if __name__=="__main__":
    unittest.main()
