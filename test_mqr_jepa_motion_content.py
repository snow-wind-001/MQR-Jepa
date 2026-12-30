"""Validate the submitted rollout from actual commands, the frozen actor and independent writes."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_motion_content as audit
from test_mqr_jepa_motion_training import Model

run,fit = audit.run,audit.fit


class MotionContentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1651)
        self.model = Model().eval().requires_grad_(False)
        self.batch = dict(original=torch.randn(8,8,12),cls=torch.randn(8,8,10),
                          command=torch.randn(8,8,4),previous=torch.randn(8,8,4))
        self.scale = dict(mean=[2.4,-.1],std=[1.2,3.])
        self.memory = run.train.pm.MotionMemory("ring",width=12,action_dim=4,memory=8)
        torch.nn.init.normal_(self.memory.recurrent.output.weight,std=.05)
        self.memory.eval().requires_grad_(False)
        device = patch.object(fit,"DEVICE","cpu")
        device.start()
        self.addCleanup(device.stop)

    def submit(self,k,batch=None):
        return run.old.submit(self.model,self.memory,run.VARIANTS[k],batch or self.batch,self.scale)

    def check(self,k,data):
        with patch.object(run.train,"parameters",return_value=({},fit.state(self.memory))):
            return audit.verify(self.model,{},0,k,self.batch,data,self.scale)

    def test_command_diagnostics_do_not_use_padded_last_command(self):
        u = torch.randn(11,8,10)
        for method in ("neutral","reverse","mismatch","actual"):
            unchanged = u.clone()
            unchanged[:,-1] = 100.
            expected = run.old.stimulate(u[:,:7],method,self.scale).numpy()
            result = audit.command(unchanged.numpy(),method,self.scale)
            np.testing.assert_array_equal(result,expected)
        with self.assertRaises(ValueError):
            audit.command(u.numpy(),"unseen",self.scale)

    def test_reconstruct_actual_planner_and_action_interventions(self):
        for k in ("ring","ring_off","ring_current","ring_reset","ring_swap","ring_mismatch","ring_reverse"):
            views = self.submit(k)
            result = self.check(k,views)
            self.assertLess(result["correction"],1.e-5)
            if k not in run.MATCHED:
                self.assertEqual(set(views),{"roll"})

    def test_reject_wrong_prefix_or_actor_and_early_change(self):
        for label in ("issued","actor","projected","plan","roll","response"):
            corrupted = {k:v.copy() for k,v in self.submit("ring").items()}
            corrupted[label][0,0,0] += .01
            with self.assertRaises(ValueError,msg=label):
                self.check("ring",corrupted)
        y = self.submit("ring")
        self.assertFalse(any(audit.changed(y,y)["count"]))
        z = self.submit("ring_swap")
        self.assertEqual(audit.changed(z,y)["count"][:3],[0,0,0])
        z["issued"][1,0,2] += .01
        with self.assertRaisesRegex(ValueError,"First command"):
            audit.changed(z,y)

    def test_forecast_does_not_use_teacher_frames_or_goal(self):
        a = self.submit("ring")
        batch = {k:v.clone() for k,v in self.batch.items()}
        batch["original"][:,1:] *= -2.
        b = self.submit("ring",batch)
        np.testing.assert_array_equal(a["roll"],b["roll"])
        self.assertFalse(np.array_equal(a["issued"],b["issued"]))
        self.assertFalse(np.array_equal(a["response"],b["response"]))

    def test_panel_must_include_exact_off_and_swap(self):
        def entry(name):
            item = dict(roll=np.zeros((2,7,192)))
            if name in run.MATCHED:
                item.update(projected=np.zeros((2,8,192)),response=np.zeros((2,4,10)),
                            actor=np.zeros((2,4,10)),plan=np.zeros((2,5,192)),issued=np.zeros((2,5,10)))
            return item
        items = {k:entry(k) for k in run.VARIANTS}
        run.behavior(items,2)
        items["ring_off"]["issued"][1,1,1] = 1.
        with self.assertRaisesRegex(ValueError,"Disable"):
            run.behavior(items,2)
        items["ring_off"] = entry("ring_off")
        items["ring_swap"]["issued"][1,2,1] = 1.
        with self.assertRaisesRegex(ValueError,"order"):
            run.behavior(items,2)

    def test_interaction_pairs_training_weights_in_order(self):
        raw = {}
        for w in (3072,0,42):
            rows = {}
            for name in (*run.MATCHED,*audit.scores.NULLS):
                v = np.full((3,7),float(w if name=="ring" else name=="gru"))
                rows[name] = dict(mse=v,residual=v,paired=v,actor=v[:,:4])
            raw[str(w)] = rows
        effects = audit.compare_arms(raw)
        self.assertEqual(effects["primary_minus"]["frozen"]["mse"]["5"]["weights"],[0.,42.,3072.])
        self.assertEqual(effects["ring_minus_gru_content_change"]["actor"]["weights"],[-1.,41.,3071.])
        raw.pop("42")
        with self.assertRaises(ValueError):
            audit.compare_arms(raw)


if __name__=="__main__":
    unittest.main()
