"""No videos, CUDA or external dataset required for the episode scoring tests."""
import unittest

import numpy as np

from analysis import mqr_jepa_real_pusht as audit
from experiments import mqr_jepa_real_motion as model


class RealForecastTests(unittest.TestCase):
    def test_window_weights_and_ties(self):
        x = np.array([[1., 2.]]*9+[[5.,0.]])
        ids = np.array([0]*9+[1])
        self.assertTrue(np.allclose(audit.by_episode(x, ids).mean(0), [3.,1.]))
        z = np.repeat(np.arange(11)[None,:,None], 3, axis=0).astype(float)
        np.testing.assert_equal(audit.retrieve(z[:,audit.TARGET],z), 1.)
        z[:,6] = z[:,8]
        np.testing.assert_equal(audit.retrieve(z[:,audit.TARGET],z), [[0.,0.,1.]]*3)
        self.assertEqual(audit.centered_spectrum(np.full((800,12),.1231))["rank"], 0.)

    def test_history_gate_requires_both_views_and_all_horizons(self):
        d = {v:{"motion_wide_past_recent":{"mse":[1,1,1],"retrieval":[0,0,.5]},
                "motion_wide_past_ring":{"mse":[.95,.95,.95],"retrieval":[0,0,.5]}}
             for v in audit.VIEWS}
        self.assertTrue(audit.history_gate(d))
        item = d[audit.VIEWS[1]]["motion_wide_past_ring"]
        item["mse"][0]=.999
        self.assertFalse(audit.history_gate(d))
        item["mse"][0]=.95
        item["retrieval"][2]=.49
        self.assertFalse(audit.history_gate(d))

    def test_earlier_key_alignment_and_zero_error(self):
        rng = np.random.default_rng(19)
        z = rng.normal(size=(8,6,14))
        u = rng.normal(size=(8,10,2))
        w = np.eye(14, 12)
        step = z[:,1:].copy()
        for a in model.past_directions(z,step,u,w,"cpu").values():
            np.testing.assert_equal(a, 0.)
        step[:,:4] += rng.normal(size=(8,4,14))
        pred = model.past_directions(z,step,u,w,"cpu")
        np.testing.assert_equal(pred["recent"], 0.)
        self.assertGreater(np.linalg.norm(pred["swap"]-pred["ring"]),.1)
        u[:,6:] *= -8.
        out = model.past_directions(z,step,u,w,"cpu")
        for k in pred:
            np.testing.assert_array_equal(pred[k][:,0], out[k][:,0])

    def test_all_adapters_ignore_targets_score_channels_and_later_commands(self):
        rng = np.random.default_rng(1311)

        def records(n):
            z = rng.normal(size=(n,11,16))
            raw = rng.normal(size=(n,50,2))
            d = dict(z=z, raw=raw, starts=np.column_stack((np.arange(n),np.zeros(n))),
                     wrong_raw=raw[::-1].copy(), zero_raw=raw*0., score_state=rng.normal(size=(n,11,2)))
            for k in ("context","one_step","cold","wrong","zero"):
                d[k]=rng.normal(size=(n,5,16))
            return d

        train, obs = records(80), records(7)
        p, fits = model.proposals(train,obs,"cpu")
        train["score_state"][:] = np.nan
        obs["score_state"][:] = np.nan
        obs["z"][:,6:] = np.nan
        for k in ("context","cold","wrong","zero"):
            obs[k][:,1:] *= -4
        for k in ("raw","wrong_raw","zero_raw"):
            obs[k][:,30:] += .7
        alt, second = model.proposals(train,obs,"cpu")
        self.assertEqual(fits, second)
        self.assertTrue(set(audit.CONTROLS) <= set(p))
        for k in p:
            np.testing.assert_allclose(p[k][:,0],alt[k][:,0],atol=1e-11,rtol=1e-11,err_msg=k)

    def test_sign_flip_pairing(self):
        spec = {"primary":"a","comparisons":["b","c"],"seed":49,"bootstrap":500,"permutation":1999}
        table = {k:{"per_episode":{"mse":np.full((32,3),v)}} for k,v in (("a",1.),("b",1.),("c",2.))}
        out = audit.contrasts(table,spec)
        self.assertEqual(out["b"]["holm"],1.)
        self.assertLess(out["c"]["holm"],.01)
        self.assertEqual(out["c"]["ci95"],[1.,1.])


if __name__=="__main__":
    unittest.main()
