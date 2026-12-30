import unittest

import numpy as np
import torch

from analysis import mqr_jepa_object_reference as ref
from experiments import mqr_jepa_object_fit as study


class TestObjectReference(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1579)
        self.x = torch.randn(2,11,2,9,dtype=torch.float64)
        axis = self.x[:,:,1,4:6]
        axis /= axis.norm(dim=-1,keepdim=True)
        self.x[...,7:] = 1.
        self.u = torch.randn(2,50,2,dtype=torch.float64)
        self.z = torch.randn(2,5,192)
        self.path = torch.randn(2,5,5,192)
        self.response = study.od.Motion(4.74,1.4)

    def test_independent_windows_and_visibility(self):
        self.x[0,5,1,8] = 0.
        inputs = (self.x,self.u,self.z,self.path)
        values = study.windows(*inputs,self.response)
        rebuilt = ref.assemble(*(v.numpy() for v in inputs),[4.74,1.4])
        for x,k in zip(values[:4],("geometry","increments","truth","valid"),strict=True):
            np.testing.assert_allclose(x.numpy(),rebuilt[k],atol=4.e-7,rtol=2.e-7)

    def test_double_recurrence_in_each_memory(self):
        data = study.windows(self.x,self.u,self.z,self.path,self.response)
        for mode in study.od.MODES:
            m = study.od.ObjectDynamics(mode,.9).double().eval()
            with torch.no_grad():
                m.output.weight.normal_()
                for method in (study.od.METHODS if mode=="ring" else ("keep",)):
                    out = m(data.path.double(),data.dz.double(),method,data.z0.double())
                    alt = ref.forward(study.fit.state(m),mode,data.path.numpy(),data.dz.numpy(),
                                      method,data.z0.numpy())
                    for a,b in zip(out,alt,strict=True):
                        np.testing.assert_allclose(a.numpy(),b,atol=1.e-11,rtol=1.e-12)

    def test_change_of_origin_does_not_change_targets(self):
        initial = self.x[:,0].numpy()
        reference = self.x[:,1].numpy()
        later = self.x[:,2:7].numpy()
        predictions = ref.relative(initial,later)[0]
        target = ref.relative(reference,later)[0]
        np.testing.assert_allclose(ref.recenter(predictions,initial,reference),target,atol=1.e-12)


if __name__=="__main__":
    unittest.main()
