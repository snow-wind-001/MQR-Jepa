import unittest

import numpy as np
import torch

from mqr.jepa import contact_path as path


class TestContactPath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1024)
        self.x = torch.randn(4,2,9,dtype=torch.double)
        self.x[...,7:] = 1.
        self.x[:,1,4:6] = self.x.new_tensor([0.,1.])
        self.g = self.x.clone()
        self.g[:,1,:2] += 13.
        self.g[:,1,4:6] = self.x.new_tensor([1.,0.])
        self.u = .13*torch.randn(4,25,2,dtype=torch.double)
        self.last = torch.randn(4,2,dtype=torch.double)
        self.z = torch.randn(4,192,dtype=torch.double)
        self.d = torch.randn(4,5,192,dtype=torch.double)
        self.scale = .19
        self.m = path.od.Motion(17.,4.7)

    def model(self,mode):
        model = path.od.ObjectDynamics(mode).double()
        with torch.no_grad():
            model.output.weight.normal_(std=.25)
        return model.eval()

    def run_model(self,net,method="keep",response=None):
        return path.linearize(net,self.x,self.g,self.last,self.u,self.z,self.d,response or self.m,self.scale,method)

    def test_derivatives_of_all_eight_variables_by_centered_differences(self):
        net = self.model("ring")
        out = self.run_model(net)
        self.assertTrue(out.valid.all())
        def f(x):
            u = self.u+self.scale*path.project(x)
            geom = path.od.geometry(path.od.trajectory(self.x,self.last,u,self.m))
            return net(geom,self.d).pose[:,-1].detach()
        for i in range(8):
            d = self.z.new_zeros(len(self.z),8)
            d[:,i] = 1.e-5
            check = (f(d)-f(-d))/(2.e-5)
            torch.testing.assert_close(out.derivative[...,i],check,atol=1.e-9,rtol=1.e-7)
        self.assertTrue(all(v.grad is None for v in net.parameters()))

    def test_no_endpoint_or_last_command_change_with_or_without_actuator_control(self):
        reference = self.run_model(self.model("ring"))
        calibrated = self.u+.012
        out = path.adjust(reference,self.u,calibrated,self.scale)
        self.assertTrue(out.enabled.all())
        self.assertGreater(float(out.command.abs().max()),.001)
        for base in (self.u,calibrated):
            for method in ("keep","opposite","reverse"):
                plan = path.combine(base,out.command,method)
                torch.testing.assert_close(plan.sum(1),base.sum(1))
                self.assertTrue(torch.equal(plan[:,20:],base[:,20:]))
                torch.testing.assert_close(self.m.predict(self.last,plan),self.m.predict(self.last,base))
                self.assertLessEqual(float((plan-base).norm(dim=2).max()),.15*self.scale+1.e-10)
                self.assertLessEqual(float((plan-self.u).norm(dim=2).max()),self.scale+1.e-10)

    def test_rank_limit_and_prediction_only_gradient(self):
        for method in ("reset","current"):
            a = self.run_model(self.model("ring"),method)
            self.assertTrue((torch.linalg.svdvals(a.derivative)[:,2:]<1.e-12).all())
            b = self.run_model(self.model("ring"),method,path.od.Motion(17.,0.))
            self.assertLess(float(b.derivative.abs().max()),1.e-12)
        zero = self.run_model(self.model("dream"))
        self.assertFalse(zero.derivative.any())
        self.assertFalse(path.adjust(zero,self.u,self.u,self.scale).command.any())

    def test_inference_context_and_frozen_inputs_work_together(self):
        with torch.inference_mode():
            model = self.model("ring")
            self.u = self.u.clone()
            before = [p.clone() for p in model.parameters()]
            out = self.run_model(model)
            self.assertGreater(float(out.derivative.norm()),1.e-8)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(before,model.parameters(),strict=True)))

    def test_missing_or_nonfinite_row_cannot_move_another_slot(self):
        model = self.model("ring")
        nominal = self.run_model(model)
        self.g[0,0,7] = 0.
        self.g[1,1,8] = 0.
        self.d[2,3,1] = torch.nan
        result = self.run_model(model)
        torch.testing.assert_close(result.valid,torch.tensor([False,False,False,True]))
        torch.testing.assert_close(result.derivative[-1],nominal.derivative[-1])
        out = path.adjust(result,self.u,self.u,self.scale)
        self.assertTrue(torch.isfinite(out.command).all())
        self.assertFalse(out.command[:3].any())

    def test_scalar_retains_projection_and_common_reverse_budget(self):
        out = self.run_model(self.model("fifo"))
        a = self.u.clone()
        a[0,18,0] += self.scale
        a[1,1,0] += .996*self.scale
        step = path.adjust(out,self.u,a,self.scale)
        self.assertLess(float(step.factor[0]),1.e-10)
        for method in ("keep","opposite","reverse"):
            plan = path.combine(a,step.command,method)
            self.assertLessEqual(float((plan-self.u).norm(dim=2).max()),self.scale+1.e-10)
        x = np.array([[1.,-2.,3.,-4.,5.,-6.,7.,-8.]])
        p = path.project(torch.from_numpy(x))
        self.assertFalse(p[:,20:].any())
        self.assertLess(float(p.sum(1).abs().max()),1.e-12)


if __name__=="__main__":
    unittest.main()
