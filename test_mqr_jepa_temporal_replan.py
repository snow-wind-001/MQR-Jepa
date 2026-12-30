"""CPU-only protocol checks for causal second solves with native early stopping."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_temporal_replan as audit
from experiments import mqr_jepa_temporal_replan as run
from test_mqr_jepa_temporal_prefix import SmallModel


class TestReplan(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(72041)
        self.n = 6
        self.stops = np.array([1,24,25,26,49,50])
        self.live = [3,4,5]

    def test_only_real_issued_commands(self):
        for width in (2,5):
            stats = self.rng.normal(size=(2,width))
            stats[1] = np.exp(stats[1])
            a = self.rng.normal(size=(6,5,5*width)).astype("f")
            b = self.rng.normal(size=(3,5,5*width)).astype("f")
            first,second = (run.inverse_transform(x, stats) for x in (a,b))
            issued = run.delivered(first, self.live, second, self.stops)
            exact = audit.command_record(a, self.live, b, self.stops, stats)
            np.testing.assert_array_equal(issued, exact)
            self.assertFalse(issued[2,25:].any())
            self.assertFalse(issued[3,26:].any())
            np.testing.assert_array_equal(issued[3,25],second[0,0])
            self.assertFalse(run.delivered(first, [], second[:0], self.stops.clip(max=25))[:,25:].any())
            with self.assertRaises(ValueError):
                run.delivered(first, [2,3,5], second, self.stops)

    def test_history_from_selected_rows_only(self):
        actions = np.arange(2*80,dtype="f").reshape(80,2)
        actions[39,1] = np.nan
        source = dict(ep_offset=np.array([0,32]), ep_len=np.array([32,48]),
                      action=actions, state=np.zeros((80,7)), pixels=np.zeros((80,1)))
        origins = [(0,0),(1,1),(1,8)]
        kept = run.view("pusht",source,origins)
        history = audit.history(kept, origins, 2)
        self.assertFalse(history[0].any() or history[1,:4].any())
        np.testing.assert_array_equal(history[1,-1],actions[32])
        self.assertEqual(history[2,-1,1],0.)
        with self.assertRaises(ValueError):
            _ = kept["action"][40:45]

    def test_same_prefix_derivatives_and_readout(self):
        def trajectory(n):
            z = self.rng.normal(size=(n,7,7))
            u = self.rng.normal(size=(n,5,10))
            z[:,2:] = audit.ref.prior.graph(SmallModel(),torch.from_numpy(z[:,0]),
                                             torch.from_numpy(u)).numpy()[:,1:]
            return z, u
        z0,u0 = trajectory(self.n)
        z,u = trajectory(len(self.live))
        old = run.tensor_path(z0,u0,"cpu")
        new = audit.trajectory(z,u)
        for first in run.prior.ARMS:
            live = run.prior.graph(SmallModel(), z, u, "cpu")
            data = run.controls(old, first, self.live, live)
            for key, plan in data.items():
                control = run.ARMS[key]
                if control.second=="direct":
                    np.testing.assert_array_equal(plan["actions"],u)
                else:
                    delta = audit.coefficients(audit.trajectory(z0,u0), new, z[:,1], self.live, first,
                                               control.feedback, plan)
                    slope = audit.ref.vjp(SmallModel(), *new, z[:,1], delta, "cpu")
                    audit.ref.verify_step(plan,*new,control.second,slope)
                    plan["beta"][0] += .00001
                    with self.assertRaises(ValueError):
                        audit.coefficients(audit.trajectory(z0,u0),new,z[:,1],self.live,first,
                                           control.feedback,plan)

    def test_action_comparisons_ignore_unissued_changes(self):
        sent = np.zeros((6,50,2), dtype="f")
        table = dict(stops=self.stops, hits=np.ones(6,bool), sent=sent)
        other = dict(table,sent=sent.copy())
        other["sent"][:,25,1] += 1.
        effect = audit.common(table,other,"pusht")
        self.assertEqual(effect["first"],[0,0,0,26,26,26])
        sent[:,25,1] = 3.
        self.assertEqual(audit.common(table,other,"tworoom")["post_clamp"],0)
        other["hits"] = np.zeros(6,bool)
        with self.assertRaises(ValueError):
            audit.common(table,other,"cube")

    def test_cube_repeat_and_signed_record(self):
        with TemporaryDirectory() as name:
            dest = Path(name)
            fields = {"live":{}, "lag":{"positions":np.ones((2,50,7)), "sent":np.ones((2,50,5),"f")}}
            first = run.write_case(dest,{},fields,"cube",False,None,{})
            fields["lag"]["positions"] += 2.e-9
            extra = {}
            self.assertEqual(run.write_case(dest,{},fields,"cube",True,first,extra), first)
            orig = audit.read_case(dest,first)
            audit.prefix.audit_cube(dest,{"lag":orig["lag"]},extra)
            fields["lag"]["sent"][0,1,1] += .001
            with self.assertRaises(ValueError):
                run.write_case(dest,{},fields,"cube",True,first,{})


if __name__ == "__main__":
    unittest.main()
