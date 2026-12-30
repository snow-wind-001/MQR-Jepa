"""No-network checks of prequential residual admission and its causal controls."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_shadow_ring as audit
from experiments import mqr_jepa_shadow_ring as run
from mqr.jepa import shadow_ring as m


class ShadowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(38577)
        self.base = torch.zeros(8,50,dtype=torch.float64)
        self.ids = torch.arange(4).repeat_interleave(2)
        self.one = torch.tensor(1.,dtype=torch.float64)
        self.events = torch.randn(8,5,2,3,dtype=torch.float64).tanh()*.35
        self.direct = torch.zeros(8,50,4,dtype=torch.float64)
        self.direction = m.read_memory(self.events,"policy")[...,0]
        self.input = m.Inputs(self.direct,self.direction,self.events)

    def test_swapping_is_not_adding(self):
        q = m.read_memory(self.events,"policy")
        swap = self.events[:,[0,2,1,3,4]]
        self.assertGreater(torch.linalg.norm(q-m.read_memory(swap,"policy")).item(),.1)
        torch.testing.assert_close(m.read_memory(self.events,"policy","swap"),m.read_memory(swap,"policy"))
        torch.testing.assert_close(m.read_memory(self.events,"policy","sum"),m.read_memory(swap,"policy","sum"))
        self.assertTrue((q.abs()<=1.).all())

    def test_mirror_symmetry_for_signed_actions(self):
        reflected = self.events.clone()
        reflected[..., :2] *= -1.
        for mode in ("ring","ema",*m.ABLATIONS):
            a = m.read_memory(self.events,"policy",mode)
            b = m.read_memory(reflected,"policy",mode)
            torch.testing.assert_close(b,-a)

    def test_activation_requires_independent_future_blocks(self):
        model = m.ReversibleRing("policy",self.one)
        for i in range(6):
            output = model.submit(i,self.base,self.input,self.ids,diagnose=True)
            self.assertEqual(model.enabled, i>=5)
            if i==2:
                self.assertEqual(model.born,2)
                self.assertTrue(torch.equal(output["calibrated"],output["ring"]))
            if i<5:
                self.assertTrue(torch.equal(self.base,output["online"]))
            else:
                self.assertGreater(float(output["online"].norm()),1.)
                self.assertTrue(torch.equal(self.base,output["mask"]))
            model.reveal(i,self.direction)
        for j in range(6,9):
            model.submit(j,self.base,self.input,self.ids)
            model.reveal(j,-self.direction)
        self.assertFalse(model.enabled)
        self.assertEqual(model.born,2)

    def test_no_gain_means_no_deployment(self):
        model = m.ReversibleRing("policy",self.one,preallocate=True)
        for i in range(6):
            out = model.submit(i,self.base,self.input,self.ids)
            self.assertFalse(model.enabled)
            self.assertTrue(torch.equal(self.base,out["online"]))
            model.reveal(i,self.base)

    def test_trigger_and_window_thresholds_are_strict(self):
        self.assertFalse(m.trigger([.05,-.05]))
        self.assertFalse(m.trigger([.03,.08]))
        self.assertTrue(m.trigger([-.04,-.08]))
        self.assertFalse(m.justified([(1.,1.,1.)]))
        self.assertFalse(m.justified([(.001,.1,.2)]*3))
        self.assertFalse(m.justified([(.9,-.2,.3),(.1,.2,.4),(.9,0.,.1)]))
        self.assertTrue(m.justified([(-2.,0.,0.)]+[(.1,.2,.3)]*3))

    def test_exact_enlargement_with_nonzero_direct_fit(self):
        x = torch.randn_like(self.direct)
        a = m.Moments(4,self.one).updated(x,self.direction,torch.ones_like(self.ids).double())
        b = a.enlarge(3)
        torch.testing.assert_close(a.solve(),b.solve()[:4])
        self.assertTrue(torch.equal(b.solve()[4:],torch.zeros(3).double()))

    def test_labels_cannot_enter_before_submission_and_outputs_do_not_alias(self):
        a,b = [m.ReversibleRing("policy",self.one,preallocate=True) for _ in range(2)]
        with self.assertRaises(ValueError):
            a.reveal(0,self.base)
        first = a.submit(0,self.base,self.input,self.ids)
        second = b.submit(0,self.base,self.input,self.ids)
        for tensor in first.values():
            tensor.fill_(43.)
        self.assertTrue(torch.equal(second["online"],self.base))
        with self.assertRaises(ValueError):
            a.submit(1,self.base,self.input,self.ids)
        with self.assertRaises(ValueError):
            a.reveal(1,self.base)
        with self.assertRaises(ValueError):
            a.reveal(0,self.base+float("nan"))
        self.assertEqual(a.round,0)
        self.assertEqual(a.reveal(0,self.direction),b.reveal(0,self.direction))
        self.assertEqual(a.pending_bytes,0)
        with self.assertRaises(ValueError):
            a.reveal(0,self.base)

    def test_no_jepa_control_and_output_dimensions(self):
        z = torch.randn(8,6,192,dtype=torch.float64)
        u = torch.randn(8,25,2,dtype=torch.float64)
        p = torch.randn(8,5,192,dtype=torch.float64)
        prefix = m.history.Prefix(z,u,p)
        scales = m.Scales.fit(prefix)
        for task in m.CHANNELS:
            d,a,b = m.CHANNELS[task]
            base = torch.zeros(8,d,dtype=torch.float64)
            future = dict(rollout=z[:,-1]) if task=="f25" else {}
            x,y = (m.prepare(task,m.history.Prefix(z,u,q),base,base[0],scales,**future)
                   for q in (p,p+1.))
            self.assertEqual(x.direct.shape,(8,d,a))
            self.assertEqual(m.read_memory(x.events,task).shape,(8,d,b))
            torch.testing.assert_close(m.read_memory(x.events,task,"no_error"),
                                       m.read_memory(y.events,task,"no_error"))
            self.assertGreater(float((m.read_memory(x.events,task)-m.read_memory(y.events,task)).norm()),.01)
        with self.assertRaisesRegex(ValueError,"Imitation"):
            m.prepare("policy",prefix,self.base,self.base[0],scales,z[:,-1])

    def test_model_budgets_include_full_pending_capacity(self):
        for task,(d,p,q) in m.CHANNELS.items():
            for enabled in (True,False):
                model = m.ReversibleRing(task,self.one,preallocate=enabled)
                inputs = m.Inputs(torch.zeros(128,d,p).double(),torch.zeros(128,d).double(),
                                  torch.zeros(128,5,2 if d==50 else d,3).double())
                model.submit(0,inputs.proxy,inputs,torch.arange(128))
                resident,limit = m.residual_bytes(task,enabled)
                self.assertEqual(resident+model.pending_bytes,limit)
                self.assertLessEqual(limit+(4214496 if d==50 else 4185920),run.CAP[task])
                if enabled:
                    self.assertEqual(limit+(4214496 if d==50 else 4185920),run.CAP[task])

    def test_dropping_the_ring_cannot_corrupt_the_direct_fit(self):
        candidates = [m.ReversibleRing("policy",self.one,preallocate=b) for b in (True, False)]
        x = m.Inputs(torch.randn_like(self.direct),self.direction,self.events)
        for step in range(4):
            values = [a.submit(step,self.base,x,self.ids)["calibrated"] for a in candidates]
            self.assertTrue(torch.equal(*values))
            for a in candidates:
                a.reveal(step,self.direction)

    def test_complete_cpu_replay_with_active_and_rolled_shadows(self):
        for task,(width,p,_) in m.CHANNELS.items():
            models = {name:m.ReversibleRing(task,self.one,preallocate=name=="fixed")
                      for name in ("growth","paired_shuffle","fixed")}
            e = torch.randn(8,5,2 if task=="policy" else 192,3).double().tanh()*.35
            h = m.read_memory(e,task)
            y = h[...,0]
            x = torch.randn(8,width,p).double()*.1
            a = m.Inputs(x,y,e)
            zeros = torch.zeros_like(y)
            logs,results = [],{k:[] for k in models}
            for i in range(8):
                block = dict(states={},feedback={})
                for k,model in models.items():
                    row = model.submit(i,zeros,a,self.ids,diagnose=True)
                    results[k].append(row["online"].numpy())
                    block["states"][k] = dict(enabled=model.enabled,born=model.born,pending=model.pending_bytes)
                    block["feedback"][k] = model.reveal(i,y,shuffle_memory=k=="paired_shuffle")
                logs.append(block)
            self.assertTrue(any(log["states"]["growth"]["enabled"] for log in logs))
            many = lambda v: np.concatenate([v.numpy()]*len(logs))
            codes = {k:audit.memory(many(e),task,k) for k in ("ring","ema",*audit.DIRECTIONS)}
            ids = np.repeat(np.arange(32),2)
            for k,values in results.items():
                recovered,_ = audit.replay(k,ids,many(zeros),many(x),many(y),codes,many(y),1.,logs)
                np.testing.assert_allclose(recovered["online"],np.concatenate(values),atol=2.e-12)


if __name__=="__main__":
    unittest.main()
