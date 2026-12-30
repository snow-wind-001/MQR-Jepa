"""Command alignment must preserve causality, measurement units and an invertible boundary."""
import unittest

import numpy as np
import torch
from torch import nn

from mqr.jepa import execution_alignment as e
from mqr.jepa import execution_readout as online
from mqr.jepa import response_horizons as calibrated
from mqr.jepa.motor_memory import givens
from analysis import mqr_jepa_ur5_execution as audit
from experiments import mqr_jepa_execution_inputs as source


class FakeJEPA(nn.Module):
    def rollout_one_step(self, z, u, history, size):
        codes = history.clone()
        codes[:, -1] = u
        next_state = z[:, -size:].mean(1) + codes[:, -size:].mean((1, 2))[:, None]
        return torch.cat((z, next_state[:, None]), 1), torch.cat((codes, u[:, None]), 1)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(65431)
        self.u = torch.randn(6, 50, 2, dtype=torch.float64)

    def head(self, kind):
        w = torch.randn(2+2*e.BASES[kind], 2, dtype=torch.float64) * .02
        w[:2] = w.new_tensor([[.82,.09],[-.11,.93]])
        return w

    def test_all_transforms_match_physical_prediction_and_roundtrip(self):
        for kind in e.BASES:
            w = self.head(kind)
            model = e.ExecutionMap.from_head(kind,w)
            past, state = model.prepare(self.u[:,:25])
            future, end = model.transform(self.u[:,25:],state)
            ref = calibrated.trajectory(self.u,kind)
            actual = torch.cat((past,future),1)
            truth = self.u @ w[:2]+(ref[:,1:]-ref[:,:-1]) @ w[2:]
            torch.testing.assert_close(actual @ w[:2],truth,atol=1.e-12,rtol=0.)
            torch.testing.assert_close(state.flatten(1),ref[:,25])
            inverse, rolled = model.transform(future,state,inverse=True)
            torch.testing.assert_close(inverse,self.u[:,25:],atol=1.e-12,rtol=0.)
            torch.testing.assert_close(rolled,end,atol=1.e-12,rtol=0.)
            self.assertEqual(model.history_bytes,state[0].numel()*8)

    def test_independent_block_triangular_replay(self):
        for kind in e.BASES:
            w = self.head(kind)
            actual = e.ExecutionMap.from_head(kind,w)
            reference = audit.Convolution(kind,w.numpy())
            a,b = self.u[:,:25],self.u[:,25:]
            for mode in ("keep","reset","swap"):
                past,state = actual.prepare(a,mode)
                val = actual.transform(b,state)[0]
                forecast = reference.transform(a.numpy(),b.numpy(),mode)
                np.testing.assert_allclose(reference.past(a.numpy()),past.numpy(),atol=1.e-13,rtol=0.)
                np.testing.assert_allclose(forecast,val.numpy(),atol=1.e-13,rtol=0.)
                np.testing.assert_allclose(reference.inverse(a.numpy(),forecast,mode),b.numpy(),
                                           atol=1.e-13,rtol=0.)

    def test_batch_boundaries_omit_targets(self):
        data = dict(z=np.zeros((7,11,192)),raw=np.zeros((7,50,2)),starts=np.zeros((7,2)))
        first = source.fields(data,np.arange(7))
        data["raw"][:,25:] = 10.
        data["z"][:,6:] = 2.
        last = source.fields(data,np.arange(7))
        for k in first["prefix"]:
            np.testing.assert_array_equal(first["prefix"][k],last["prefix"][k])
        self.assertTrue(last["given"]["u"].all() and last["observed"]["seen"].all())

    def test_unmapped_forecasts_use_true_horizons_and_equal_episode_weights(self):
        ids = np.r_[np.arange(80,136),np.full(295,80)]
        z = np.zeros((len(ids),11,192))
        z[:,6:] = np.arange(1.,6.)[None,:,None]
        z[ids==80,6:] *= 2.
        data = dict(z=z,raw=np.zeros((len(ids),50,2)),starts=ids[:,None])
        values = {"raw_"+k:np.zeros_like(z[:,6:]) for k in (*audit.KEYS,"swap","reset","wrong")}
        values["raw_direct"] = z[:,6:].copy()
        values["direct"] = np.zeros((len(ids),25,2))
        values["f25_ring"] = z[:,10].copy()
        score = audit.losses(data,values)
        self.assertEqual(score["raw"]["direct"]["25"],[0.]*56)
        self.assertEqual(score["visual"]["ring"]["25"],[0.]*56)
        for h in (5,15,25):
            self.assertEqual(score["raw"]["ring"][str(h)],[(2*h//5)**2]+[(h//5)**2]*55)
        del values["raw_reset"]
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            audit.losses(data,values)

    def test_only_unseen_portion_changes(self):
        for kind in e.BASES:
            model = e.ExecutionMap.from_head(kind,self.head(kind))
            current, state = model.prepare(self.u[:,:25])
            for m in ("swap","reset"):
                shown, altered = model.prepare(self.u[:,:25],m)
                self.assertTrue(torch.equal(shown,current))
                self.assertEqual(torch.equal(altered,state),kind == "static")
            for inverse in (False, True):
                raw = self.u[:,25:].clone()
                before = model.transform(raw,state,inverse=inverse)[0]
                raw[:,10:] *= 3.
                raw[0] *= -1.
                later = model.transform(raw,state,inverse=inverse)[0]
                torch.testing.assert_close(before[1:,:10],later[1:,:10],atol=0.,rtol=0.)
                self.assertFalse(torch.equal(before[1:,10:],later[1:,10:]))

    def test_singular_and_incomplete_inputs_fail_closed(self):
        w = self.head("recent1")
        w[2:] = -w[:2]
        with self.assertRaises(ValueError):
            e.ExecutionMap.from_head("recent1",w)
        w[:2] = 0
        with self.assertRaises(ValueError):
            e.ExecutionMap.from_head("recent1",w)
        w = self.head("recent3")
        with self.assertRaises(ValueError):
            e.ExecutionMap.from_head("recent3",w[:-2])
        model = e.ExecutionMap.from_head("ring3",w)
        for x in (self.u[:,:26],self.u[:,:25].float(),self.u[:,:25]*np.nan):
            with self.assertRaises(ValueError):
                model.prepare(x)

    def test_joint_not_state_only_energy(self):
        history = torch.zeros(6,3,2,dtype=torch.float64)
        total = 0.
        for u in self.u.unbind(1):
            history, out = givens(history,u)
            total += out.square().sum()
        torch.testing.assert_close(self.u.square().sum(),total+history.square().sum())
        self.assertGreater(float(total),0.)

    def test_forecast_never_reads_later_commands(self):
        z = torch.randn(6,3,192,dtype=torch.float64)
        model = FakeJEPA().eval()
        stats = self.u.new_tensor([[.11,-.22],[.17,.33]])
        first = e.imagine(model,z,self.u[:,:25],self.u[:,25:],stats)
        self.assertEqual(first.shape,(6,5,192))
        for t in (1,3):
            wrong = self.u.clone()
            wrong[:,25+t*5:] *= -8.
            replay = e.imagine(model,z,wrong[:,:25],wrong[:,25:],stats)
            self.assertTrue(torch.equal(first[:,:t],replay[:,:t]))
            self.assertFalse(torch.equal(first[:,t:],replay[:,t:]))
        with self.assertRaises(ValueError):
            e.imagine(model,z[:,:2],self.u[:,:25],self.u[:,25:],stats)

    def test_separate_streams_and_pre_update_isolation(self):
        z = torch.randn(6,8,192,dtype=torch.float64)
        data = online.Observation(self.u[:,:25],z[:,:3])
        maps = {}
        for key,name in e.HEADS.items():
            kind = name.split("_")[1]
            maps[key] = e.ExecutionMap.from_head(kind,self.head(kind))
        stats = self.u.new_tensor([[.1,-.2],[.7,.9]])
        model = FakeJEPA().eval()
        u = self.u[:,25:]
        def prepare():
            return online.Stream(model,stats,maps,data,u,z[:,3:],self.u.new_tensor(4.),torch.arange(4))
        a,b = prepare(),prepare()
        with self.assertRaises(RuntimeError):
            a.forecast(0,u)
        x = a.issue(0,maps,data,z[:,-1])
        with self.assertRaises(RuntimeError):
            a.issue(0,maps,data,z[:,-1])
        other = z[:,-1].clone()
        other[0] *= -2.
        y = b.issue(0,maps,data,other)
        self.assertEqual(set(x),set(e.COMMON+e.POLICY))
        for k in x:
            torch.testing.assert_close(x[k][1:],y[k][1:],atol=0.,rtol=0.)
        self.assertFalse(torch.equal(x["ring"],y["ring"]))
        f, _ = a.forecast(0,u)
        g, _ = b.forecast(0,u)
        for k in f:
            torch.testing.assert_close(f[k],g[k],atol=0.,rtol=0.)
        with self.assertRaises(RuntimeError):
            a.learn(0,z[:,3:])
        a.mismatch(0,torch.arange(6).roll(2))
        a.learn(0,z[:,3:])
        self.assertEqual((a.rows,a.round,a.stage),(12,1,"ready"))
        with self.assertRaises(RuntimeError):
            a.issue(0,maps,data,z[:,-1])
        a.issue(1,maps,data,z[:,-1])


if __name__ == "__main__":
    unittest.main()
