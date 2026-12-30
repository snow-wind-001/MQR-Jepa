"""Episode consistency checks independent of a simulator or checkpoint."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mqr.jepa import consistency as c
from mqr.jepa import local_live as old


class ConsistencyTest(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(32119)
        self.ids = [1,3,6,7]
        self.goal = torch.randn(4,13,generator=self.g)

    def plan(self, n, axes):
        def random(*dims):
            return torch.randn(n,*dims,generator=self.g)
        return c.Plan(random(13), random(5,13), random(25,axes))

    def fit(self, name, x, y, goal=None, slots=None):
        p = c.POLICIES["consistency_"+name]
        memo, _ = c.remember(x, p, .8)
        return c.revise(y, self.goal if goal is None else goal, memo,
                        self.ids if slots is None else slots, p, .8)

    def test_existing_two_axis_plans(self):
        x,y = self.plan(9,2),self.plan(4,2)
        names = dict(always="adaptive",swap="swap",sum="sum",endpoint="endpoint",
                     matched="action_matched",action="action_two",full="full",second="second",damp="dampen")
        def wrap(plan):
            return old.Solve(plan.start,plan.imagined,plan.commands)
        for name, prior in names.items():
            cfg = old.CONTROLS["local_"+prior]
            old_first = old.remember(wrap(x),cfg,.8)
            base, info = old.revise(wrap(y),self.goal,cfg,.8,old_first,self.ids)
            new, data = self.fit(name,x,y)
            self.assertTrue(torch.equal(base,new))
            self.assertTrue(torch.equal(data["requested"],info["requested"]))

    def test_cube_axis_passthrough_and_exact_gate(self):
        x,y = self.plan(9,5),self.plan(4,5)
        guarded, log = self.fit("guard",x,y)
        always, raw = self.fit("always",x,y)
        expected = torch.where(log["passed"][:,None,None],always,y.commands)
        self.assertTrue(torch.equal(expected,guarded))
        self.assertTrue(torch.equal(log["requested"],raw["requested"]))
        for name in c.POLICIES:
            plan, _ = self.fit(name.removeprefix("consistency_"),x,y)
            self.assertTrue(torch.equal(plan[:,:10],y.commands[:,:10]))
            self.assertTrue(torch.equal(plan[:,:,3:],y.commands[:,:,3:]))
            self.assertLessEqual(float((plan-y.commands).norm(dim=2).max()),.800001)
            altered = replace(x,commands=x.commands.clone())
            altered.commands[:,:,3:] *= 123
            other, _ = self.fit(name.removeprefix("consistency_"),altered,y)
            self.assertTrue(torch.equal(plan,other))

    def test_reject_equality_and_no_excitation(self):
        y = torch.tensor([[1.,0.]]*4+[[0.,0.],[1.e-9,0.]])
        p = torch.tensor([[2.,0.],[0.,0.],[.5,0.],[1.,1.],[0.,0.],[1.e-9,0.]])
        self.assertEqual(c.consistent(p,y,1.).tolist(), [False,False,True,False,False,False])
        x,y = self.plan(9,2), self.plan(4,2)
        x.commands.zero_()
        result, log = self.fit("guard",x,y)
        self.assertFalse(log["passed"].any())
        self.assertTrue(torch.equal(result,y.commands))

    def test_cube_rank_and_packing(self):
        x = self.plan(31,5)
        x.commands[0] = 0.
        cfg = c.POLICIES["consistency_guard"]
        memory, log = c.remember(x,cfg,.8)
        self.assertEqual(int(memory.count.max()),4)
        self.assertEqual(int(memory.count[0]),1)
        self.assertGreaterEqual(float(log["retained"].min()),.95-1.e-11)
        self.assertEqual(memory.nbytes, int(memory.count.sum())*16*8+31*(16+13*4+3*8))
        for name in ("damp","second"):
            self.assertEqual(c.remember(x,c.POLICIES["consistency_"+name],.8),(None,{}))

    def test_primal_readout_no_measured_row(self):
        x,y = self.plan(9,5),self.plan(4,5)
        _,log = self.fit("full",x,y)
        def examples(p):
            z = torch.cat((p.start[:,None],p.imagined),1).double().diff(dim=1)
            u = p.commands[:,:,:3].double().reshape(len(z),5,5,3).sum(2)
            return z,u
        (a,b),(d,e) = examples(x),examples(y)
        X = torch.cat((a[self.ids],d),1)
        labels = torch.cat((b[self.ids],e),1)
        ridge = X.square().sum(2).mean(1)*.01
        gram = X.transpose(1,2)@X+ridge[:,None,None]*torch.eye(X.shape[2])
        W = torch.linalg.solve(gram,X.transpose(1,2)@labels)
        predicted = (y.start.double()-x.start[self.ids].double())[:,None]@W
        requested = (self.goal.double()-y.start.double())[:,None]@W
        torch.testing.assert_close(log["estimate"],predicted[:,0],atol=1.e-10,rtol=1.e-10)
        torch.testing.assert_close(log["requested"],requested[:,0]-e.sum(1),atol=1.e-10,rtol=1.e-10)

    def test_inactive_slots_and_cold_second(self):
        x,y = self.plan(9,5),self.plan(4,5)
        ref, _ = self.fit("guard",x,y)
        a,_ = self.fit("second",x,y)
        x.commands[[0,2,4,5,8]] += 5.
        self.assertTrue(torch.equal(ref,self.fit("guard",x,y)[0]))
        x.commands.zero_()
        self.assertTrue(torch.equal(a,self.fit("second",x,y)[0]))
        for invalid in ([1,1,2,3], [2,1,4,6], [1,3,6,9], [-1,3,6,7]):
            with self.assertRaises(ValueError):
                self.fit("guard",x,y,slots=invalid)

    def test_exact_zero_round_trip(self):
        g = np.random.default_rng(3812)
        for width in (2,5):
            blocks = g.normal(size=(9,5,width*5)).astype("f")
            stats = np.stack((g.normal(size=width),np.exp(g.normal(size=width))))
            physical = c.decode(blocks,stats)
            rebuilt, err = c.encode(blocks,physical,stats)
            self.assertEqual(err,0.)
            self.assertEqual(rebuilt.tobytes(),blocks.tobytes())
            physical[:,10:,:2] += .2
            rebuilt, _ = c.encode(blocks,physical,stats)
            self.assertTrue(np.array_equal(rebuilt[:,:2],blocks[:,:2]))
            self.assertTrue(np.array_equal(rebuilt.reshape(9,25,width)[:,:,2:],blocks.reshape(9,25,width)[:,:,2:]))
            physical[0,1,1] += 1.
            with self.assertRaises(ValueError):
                c.encode(blocks,physical,stats)

    def test_independent_projectors(self):
        from analysis import mqr_jepa_consistency as audit
        for axes in (2,3):
            x = torch.randn(32,5,15,generator=self.g,dtype=torch.double)
            u = torch.randn(32,5,axes,generator=self.g,dtype=torch.double)
            for mode, expected in audit.projections(x.numpy(),u.numpy(),.5).items():
                basis = c.directions(x,u,.5,mode)
                q = basis.q*basis.active()[:,:,None]
                np.testing.assert_allclose((q.transpose(1,2)@q).numpy(),expected,rtol=0.,atol=1.e-10)

    def test_gate_corruption_detected(self):
        from analysis import mqr_jepa_consistency as audit
        from experiments import mqr_jepa_intact_eval as e1
        policy = c.POLICIES["consistency_guard"]
        x,y = self.plan(9,5), self.plan(4,5)
        x.commands[1,:,:3] = 0.
        memo, first = c.remember(x,policy,1.)
        result, log = c.revise(y,self.goal,memo,self.ids,policy,1.)
        def pack(t):
            return e1.packed_array(t.numpy().reshape(len(t),5,25))
        def stats(data):
            return dict(compute_ms=0.,wall_ms=0.,**{k:v.tolist() for k,v in data.items()})
        def make(p):
            cmd = p.commands.numpy()
            u = cmd[:,:,:3].astype(float).reshape(len(cmd),5,5,3).sum(2)
            z = p.start.numpy().astype(float)
            d = np.diff(np.concatenate((z[:,None],p.imagined.numpy()),axis=1),axis=1)
            return dict(x=d,z=z,g=self.goal.numpy(),u=u,slots=self.ids,physical=cmd,
                        nominal=cmd.reshape(len(cmd),5,25),end=p.imagined[:,-1].numpy(),
                        p=audit.projections(d,u,1.))
        a = dict(**stats(first),forecast_bytes=0,extra_bytes=memo.nbytes)
        b = dict(**stats(log),nominal=pack(y.commands))
        call = {}
        trace = dict(plans=[a,b],solver_calls=[{},call],live_steps=[50]*9)
        row = dict(mode=policy.mode,trace=trace)
        inputs = [make(x),make(y)]
        def inspect(proposal):
            array = proposal.numpy().reshape(4,5,25)
            call.update(plan_sha256=audit.digest(array),per_slot_sha256=list(map(audit.digest,array)))
            b.update(adjusted=pack(proposal),nonzero_updates=int((array!=inputs[1]["nominal"]).any((1,2)).sum()))
            sent = np.zeros((50,9,5),dtype="f")
            sent[25:,self.ids] = proposal.numpy().transpose(1,0,2)
            with patch.object(audit,"executed",return_value=sent):
                audit.method_audit(row,np.array([[0.]*5,[1.]*5]),1.,inputs)
        inspect(result)
        b["passed"][0] = True
        with self.assertRaises(ValueError):
            inspect(result)
        b["passed"][0] = False
        for k in (0,4):
            broken = result.clone()
            broken[0,-1,k] = torch.nextafter(broken[0,-1,k],torch.tensor(float("inf")))
            with self.assertRaises(ValueError):
                inspect(broken)

    def test_reacher_inner_step_stop(self):
        from analysis import mqr_jepa_consistency as audit
        q = [1.,1.]
        near = [1.02,1.01]
        sub = [[dict(q=q,last=True)]]
        state = dict(after=[q],target=q,internal=sub,slot=0)
        row = dict(task="reacher",physical=[state],starts=[[0,0]],n_eval=1,
                   episode_successes=[1],trace=dict(live_steps=[1]))
        env = dict(qpos=np.tile(q,(26,1)))
        def check():
            with patch.object(audit,"executed",return_value=np.zeros((1,1,2))):
                audit.physics(row,env,np.array([0]),row)
        check()
        sub[0].insert(0,dict(q=near,last=True))
        with self.assertRaises(ValueError):
            check()
        sub[0].pop(0)
        row["episode_successes"] = [0]
        with self.assertRaises(ValueError):
            check()


if __name__ == "__main__":
    unittest.main()
