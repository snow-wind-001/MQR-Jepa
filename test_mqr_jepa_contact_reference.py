"""Independent reconstruction of the closed geometry, admission and sufficient statistics."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_reference as r
from experiments import mqr_jepa_contact_online as s
from test_mqr_jepa_contact_online import sample


class IndependentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1097)
        self.x = sample(11)
        self.data = {k:v.numpy() for k,v in self.x._asdict().items()}

    def test_features(self):
        for mode in s.online.DIM:
            x = s.online.features(self.x,mode).numpy()
            np.testing.assert_allclose(x,r.design(self.data,mode),atol=2.e-14,rtol=1.e-13)

    def test_reference_follows_own_earlier_batches(self):
        for name in s.online.ARMS:
            original = s.online.Stream(name,"cpu")
            reference = r.Auditor(name)
            for i in range(5):
                x = sample(11)
                target = torch.randn(11,4,dtype=torch.double)
                mask = torch.arange(11)>=i
                data = {k:v.numpy() for k,v in x._asdict().items()}
                pending,values = s.commit({name:original},x)
                info = original.observe(pending[name],target,mask)
                fields = {k[len(name)+1:]:v for k,v in values.items() if k.startswith(name+"_")}
                gap = reference.step(data,target.numpy(),mask.numpy(),info,fields)
                self.assertLess(gap,1.e-12)

    def test_reject_fitted_on_current_batch(self):
        x = self.data
        a = r.Auditor("single")
        expected = a.forecasts(x)
        expected["forecast"] = x["pose"] + .25
        with self.assertRaises(ValueError):
            a.step(x,expected["forecast"],np.ones(11,bool),{},expected)

    def test_no_labels_for_missing_objects(self):
        images = np.ones((4,2,9))
        images[:,1,5] = 0
        images[2,1,8] = 0
        rows = np.asarray([1,2])
        y,valid = r.labels(images,rows,images[rows])
        np.testing.assert_array_equal(valid,[False,True,False,False])
        self.assertFalse(y.any())


if __name__ == "__main__":
    unittest.main()
