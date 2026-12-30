"""Independent checks of decision timing, input units, controls and paired estimands."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_directional_memory as ref
from experiments import mqr_jepa_directional_memory as fit

dm = fit.net


class DirectionalFit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4672)
        rng = np.random.default_rng(441)
        axis, shapes = fit.src.series("pusht", True)
        u = rng.normal(size=(16, 5, 10)).astype("f")
        self.x = dict(start=rng.normal(size=(16, 192)), goal=rng.normal(size=(16, 192)),
                      paths=rng.normal(size=(16, 5, 5, 192)),
                      history=rng.normal(size=(16, 5, 2)).astype("f"), axis=axis, pattern=shapes,
                      requests=fit.src.requests(u, axis, shapes))
        self.x["history"][3, :2] = 0.
        self.scale = rng.uniform(.1, .9, (2, 2))
        h = self.x["history"].copy()
        h -= self.scale[0]
        h /= self.scale[1]
        self.signature = fit.digest(h.reshape(16, 1, -1))
        self.inp = fit.describe(self.x, self.scale, self.signature)

    def test_units_and_nominal_only(self):
        before = ref.histories(self.x, self.scale)
        for u, v in zip(self.inp, before):
            np.testing.assert_allclose(u.numpy(), v, rtol=1.e-12, atol=1.e-12)
        self.x["paths"][:, 1:] = np.nan
        again = fit.describe(self.x, self.scale, self.signature)
        self.assertTrue(torch.equal(self.inp.x, again.x))
        with self.assertRaisesRegex(ValueError, "History standardization"):
            fit.describe(self.x, 2*self.scale, self.signature)

    def test_independent_numpy_models_and_interventions(self):
        for name in fit.METHODS:
            if name == "ridge":
                continue
            kind = name if name in dm.KINDS else "ring"
            model = dm.DirectionalMemory(2, kind).double()
            model.normalize_from(self.inp.x)
            out = fit.estimate(model, self.inp, "keep" if name == kind else name)
            alt = ref.recover(name, fit.training.state(model), *(v.numpy() for v in self.inp))
            for a,b in zip(out, alt):
                np.testing.assert_allclose(fit.array(a), b, atol=1.e-12)

    def test_linear_ridge_shapes_order_and_sign(self):
        x = self.inp
        stats = dict(center=x.x.mean((0,1)), scale=x.x.std((0,1)).clamp_min(.025))
        design = fit.linear_features(x, **stats)
        stats.update({k:torch.randn(v.size(-1), dtype=torch.double) for k,v in design._asdict().items()})
        out = fit.linear_estimate(x, stats)
        alt = ref.recover("ridge", {k:v.numpy() for k,v in stats.items()}, *(v.numpy() for v in x))
        for a,b in zip(out,alt):
            np.testing.assert_allclose(a.numpy(), b, atol=1.e-12)
        neg = fit.linear_estimate(x._replace(axis=-x.axis),stats)
        self.assertTrue(torch.equal(neg.odd,-out.odd))
        self.assertTrue(torch.equal(neg.even,out.even))

    def test_silent_horizons_have_no_loss(self):
        x = torch.randn(16,5,4,dtype=torch.double)
        x[:, 3:, 0] = x[:, 1:3, 0]
        mask = torch.ones_like(x,dtype=torch.bool)
        mask[..., -1] = False
        y = dm.contrasts(x,mask)
        s = fit.summarize(y)
        target = fit.standard(y,s)
        for z in target:
            z[:, -1] += 100.
        self.assertFalse(fit.loss(target,y,s).any())
        with self.assertRaisesRegex(ValueError, "GPU 0 required"):
            fit.linear_fit(None,(self.inp,y),None,None,False)

    def test_heterogeneous_ensemble_and_ties(self):
        a = torch.randn(3,16,4,2,dtype=torch.double)
        b = a*.5
        a[:,0] = 0.
        b[:,0] = .4
        a[:,1] = b[:,1] = 0.
        action, score, gain = ref.decision(a.numpy(),b.numpy())
        res = dm.rank(a,b)
        np.testing.assert_array_equal(action,res.choice.numpy())
        np.testing.assert_allclose(score,res.score.numpy(),atol=1.e-14)
        np.testing.assert_allclose(gain,res.gain.numpy(),atol=1.e-14)
        self.assertEqual(action[:2].tolist(),[1,0])

    def test_sign_probabilities_and_stratified_counts(self):
        self.assertAlmostEqual(ref.exact(5,0), .0625)
        self.assertAlmostEqual(ref.exact(0,0), 1.)
        self.assertAlmostEqual(ref.exact(1,3), .625)
        weight = np.repeat(ref.TRAIN,3)
        hits = np.zeros((9,len(ref.INDEX)),bool)
        hits[:3,ref.INDEX.index("ring")] = True
        d,s = ref.effects(hits,weight,99141,101)
        self.assertEqual(ref.compare(d,s)["direct"]["ci"], [1./3,1./3])
        with self.assertRaisesRegex(ValueError, "Wrong weights"):
            ref.effects(hits[:-1],weight[:-1],99141,101)

    def test_early_stops_count_as_control_and_not_measurements(self):
        hits = np.array([[1,0,0,0,0],[0,1,0,1,1],[1,1,0,1,0]], bool)
        stop = np.where(hits,3,25)
        valid = stop[...,None] >= np.array(ref.HORIZONS)
        visual = np.zeros(valid.shape)
        rows = dict(success=hits, stop=stop, changed=~hits, effective=hits, weight=np.array(ref.TRAIN),
                    valid=valid, z=visual,spatial=visual)
        result = ref.hits(rows,np.array([0,1,2]))
        self.assertEqual((result["success"],result["saved"],result["lost"]),(2,1,1))
        self.assertEqual(result["distances"]["5"]["n"],0)
        self.assertEqual(result["uniform_same_rows"],2.25)


if __name__ == "__main__":
    unittest.main()
