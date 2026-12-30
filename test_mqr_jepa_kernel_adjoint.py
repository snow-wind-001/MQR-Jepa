"""Probe the actual inference boundary, explicit predictor VJPs and control receipts."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_kernel_adjoint as audit
from analysis import mqr_jepa_kernel_reference as ref
from experiments import mqr_jepa_kernel_adjoint as trial
from experiments import mqr_jepa_kernel_world as world

kernel = world.method


class Direct(nn.Module):
    """Minimal causal actor, matching the released history and inference-mode convention."""
    def __init__(self, width: int):
        super().__init__()
        self.predictor = nn.Module()
        self.predictor.pos_embedding = nn.Parameter(torch.zeros(1,3,8))
        self.action_encoder = nn.Linear(width,8)
        self.actor = nn.Linear(24,width)
        self.calls = 0

    def goal_intent(self, z, g, remaining):
        return (g-z)/remaining

    def predict(self, x, a):
        self.calls += 1
        return (x+a).tanh().cumsum(1)/3.

    def rollout_one_step(self,z,u,a,n):
        tail = a.clone()
        tail[:,-1] = u
        # The released predictor copies the cropped command context before its linear map.
        q = self.predict(z[:,-n:],self.action_encoder(tail[:,-n:].clone()))[:,-1:]
        return torch.cat((z,q),1),torch.cat((tail,u[:,None]),1)

    @torch.inference_mode()
    def get_action(self,z,g,a):
        z,a = z[:,None],a[:,None]
        actions = []
        for i in range(5):
            delta = self.goal_intent(z[:,-1],g,5-i)
            u = self.actor(torch.cat((z[:,-1],delta,self.action_encoder(a[:,-1])),1))
            actions.append(u)
            z,a = self.rollout_one_step(z,u,a,3)
        return torch.stack(actions,1)


class TestKernelControl(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9341)

    def records(self,width=10):
        model = Direct(width).eval().requires_grad_(False)
        logs = []
        changes = {}
        with torch.inference_mode():
            for second,idx in ((False,[0,1,2,3]),(True,[0,2])):
                n = len(idx)
                x,g,a = torch.randn(n,8),torch.randn(n,8),torch.randn(n,width)
                u = model.get_action(x,g,a)
                calls = model.calls
                cap = world.Capture(model,second)
                path,goal,proposal = cap(x,g,a)
                self.assertEqual(model.calls-calls,5)
                self.assertTrue(torch.equal(u,proposal))
                self.assertTrue(torch.equal(g,goal))
                seen = torch.cat((x[:,None],goal[:,None],path.prediction),1)
                log = dict(seen=world.pack(seen),nominal=world.pack(u),slots=idx)
                with torch.inference_mode(False), torch.set_grad_enabled(second):
                    if not second:
                        support = {k:kernel.remember(path,k) for k in kernel.ARMS}
                        log["bytes"] = support["ring"].nbytes
                    else:
                        for k,v in support.items():
                            result = kernel.revise(v,idx,path,goal,cap.leaves,retain_graph=True)
                            changes[k] = world.details(result)
                        log.update(changes["ring"],bytes=0)
                logs.append(log)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        return model,logs,changes

    def test_unchanged_proposals_and_independent_jacobian(self):
        for width in (10,25):
            model,logs,changes = self.records(width)
            proposals,stats = ref.verify(model,logs,changes,trial.ARMS,"cpu")
            self.assertEqual(set(proposals),set(trial.ARMS))
            self.assertEqual(set(stats),set(kernel.ARMS))
            for u in proposals.values():
                self.assertTrue(np.array_equal(u[:,:2],proposals["direct"][:,:2]))

    def test_gradient_and_feedback_tampering(self):
        model,logs,changes = self.records()
        for field in ("beta","gradient","step","factor"):
            altered = copy.deepcopy(changes)
            view = altered["full_grad"]
            if field in ("beta","factor"):
                view[field][0] += .01
            else:
                view[field] = world.pack(torch.zeros(2,5,10))
            with self.assertRaises(ValueError):
                ref.verify(model,logs,altered,trial.ARMS,"cpu")

    def test_branch_cannot_be_omitted_or_moved(self):
        model,logs,changes = self.records()
        self.assertFalse(ref.verify(model,logs[:1],{},trial.ARMS,"cpu")[1])
        with self.assertRaises(ValueError):
            ref.verify(model,logs[:1],changes,trial.ARMS,"cpu")
        del changes["full_grad"]
        with self.assertRaises(ValueError):
            ref.verify(model,logs,changes,trial.ARMS,"cpu")

    def test_scalar_derivative_at_an_empty_path(self):
        q = torch.zeros(2,5,6,dtype=torch.double,requires_grad=True)
        out = ref.embedding(q,"ring")
        self.assertTrue(torch.equal(out,torch.zeros_like(out)))
        self.assertTrue(torch.equal(torch.autograd.grad(out.sum(),q)[0],torch.ones_like(q)))

    def test_no_differences_after_either_stop(self):
        x = np.zeros((50,2),dtype=np.float32)
        y = x.copy()
        y[35:,0] = 1.
        for t in (35,36):
            commands = dict(direct=x,ring=y,adjoint=x)
            steps = {k:trial.physics.evidence(v,True,np.ones((t,4))) for k,v in commands.items()}
            trial.physics.compare(commands,tuple(commands),steps)
            self.assertEqual(steps["ring"]["change"]["direct"]["first"],36 if t==36 else 0)
            issued = {k:v[:t] for k,v in commands.items()}
            audit.compare(issued,steps)
            if t==35:
                steps["ring"]["success"] = 0
                with self.assertRaises(ValueError):
                    audit.compare(issued,steps)

    def test_prefix_change_and_unexplained_stop(self):
        x = np.zeros((50,2),dtype=np.float32)
        commands = dict(direct=x,ring=x.copy(),adjoint=x)
        steps = {k:trial.physics.evidence(v,True,np.ones((35,4))) for k,v in commands.items()}
        steps["ring"] = trial.physics.evidence(x,True,np.ones((36,4)))
        with self.assertRaises(ValueError):
            trial.physics.compare(commands,tuple(commands),steps)
        commands["ring"][34] += .1
        with self.assertRaises(ValueError):
            trial.physics.compare(commands,tuple(commands),steps)

    def test_cube_tolerance_is_not_applied_to_any_other_task(self):
        row = dict(task="cube",physical=[dict(slot=0,initial=[0.],target=[1.],integration=0,after=[[1.]])])
        item = copy.deepcopy(row)
        item["physical"][0].update(integration=1,after=[[1.+1.e-9]])
        self.assertEqual(trial.matched(row,item)["different"],1)
        item["physical"][0].update(after=[[1.+1.e-6]])
        with self.assertRaises(ValueError):
            trial.matched(row,item)
        item["physical"][0].update(after=[[1.+1.e-12]])
        row["task"] = item["task"] = "pusht"
        with self.assertRaises(ValueError):
            trial.matched(row,item)

    def test_history_width_without_full_actions(self):
        for width in (2,5):
            data = world.HistoryRows(None,width)
            self.assertEqual(data.get_col_data("action").shape,(0,width))
            with self.assertRaises(ValueError):
                data.get_col_data("pixels")

    def test_stale_or_missing_second_audit_blocks_aggregation(self):
        with TemporaryDirectory() as location:
            path = Path(location)/"audit.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                audit.confirm(path,"design",{"one":"input"},False)
            signature = audit.confirm(path,"design",{"one":"input"},True)
            self.assertEqual(signature,audit.confirm(path,"design",{"one":"input"},False))
            for design,item in (("another","input"),("design","two")):
                with self.assertRaises(ValueError):
                    audit.confirm(path,design,{"one":item},False)
            path.write_text("[]")
            with self.assertRaises(ValueError):
                audit.confirm(path,"design",{"one":"input"},False)


if __name__ == "__main__":
    unittest.main()
