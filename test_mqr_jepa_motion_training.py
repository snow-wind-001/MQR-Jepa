"""Paired SGD schedules, true recurrent gradients and corrected upstream execution."""
import unittest

import torch

from analysis import mqr_jepa_motion_training as audit
from test_mqr_jepa_predictor_fusion import ToyModel

m = audit.run


class Model(ToyModel):
    def rollout_one_step(self,z,u,previous,k):
        a = previous.clone()
        a[:,-1] = u
        p = self.predict(z[:,-k:],a[:,-k:])[:,-1:]
        return torch.cat([z,p],1),torch.cat([a,u[:,None]],1)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(57187)
        self.z = torch.randn(6,8,12)
        self.u = torch.randn(6,8,4)
        self.model = Model().requires_grad_(False).eval()

    def test_counts_and_initialization(self):
        weights = m.fit.hashes(m.build(0,"ring","cpu"))
        for name in m.RECIPES:
            net = m.build(0,name,"cpu")
            n = sum(p.numel() for p in net.parameters())
            self.assertGreaterEqual(n,31264)
            if name!="linear":
                self.assertEqual(n,31264)
                self.assertTrue(all(weights[k]==v for k,v in m.fit.hashes(net).items()
                                    if not k.endswith(".initial")))

    def test_independent_reshuffle(self):
        for w in m.TRAIN:
            actual = m.batches(w,False)
            self.assertEqual(len(actual),256)
            check = audit.order(w,audit.digest(torch.cat(actual).numpy()))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(check,actual,strict=True)))
            self.assertFalse(torch.equal(actual[0],actual[64]))

    def test_only_an_active_memory_transmits_pure_history(self):
        for name in m.pm.CELLS:
            net = m.pm.MotionMemory(name,width=12,action_dim=4,memory=8)
            torch.nn.init.normal_(net.recurrent.output.weight,std=.09)
            g = m.history_gradient(self.model,net,self.z,self.u)
            self.assertEqual(g>0.,name not in ("instant","last"))
            pred = net.imagine(self.model,self.z[:,0],self.u[:,:7])
            err = audit.correction(self.model,self.z[:,0],self.u[:,:7],pred,m.fit.state(net),name,"keep")
            self.assertLess(err["correction"],1.e-5)

    def test_initial_loss_records_and_actual_gradients(self):
        ref = m.pm.motion(self.u[:,:7],m.pm.action_fit(self.z,self.u[:,:7]))
        for kind in ("ring","instant","last","linear"):
            net = m.pm.MotionMemory(kind,width=12,action_dim=4,memory=8)
            opt = torch.optim.AdamW(net.parameters(),lr=.001,foreach=False)
            x = m.update(self.model,net,self.z,self.u,ref,True,opt)
            y = m.update(self.model,net,self.z,self.u,ref,True,opt)
            self.assertNotEqual(x["submitted"],y["submitted"])
            if kind!="linear":
                self.assertEqual(y["gradients"]["recurrent.cell.weight_hh"]==0.,kind=="last")
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))


if __name__=="__main__":
    unittest.main()
