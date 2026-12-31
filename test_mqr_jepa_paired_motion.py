"""No network or recording access. Exercise causal inputs, chronological fits and motion readout."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import mqr_jepa_paired_motion as audit
from experiments import mqr_jepa_paired_motion as run
from mqr.jepa import paired_motion as pm


def camera(n: int = 24) -> dict:
    rng = np.random.default_rng(298)
    return dict(raw=rng.normal(size=(n, 11, 192)), **{"0": rng.normal(size=(n, 11, 192)).astype("f")})


class PairedMotionTests(unittest.TestCase):
    def test_three_horizon_target_and_feature_reference(self):
        a = camera()
        q = run.observe(a, 0, np.arange(24), "cpu")
        s = run.observe(a, 0, np.arange(19), "cpu").scales()
        expected, n = audit.features(a, 0, 19)
        np.testing.assert_allclose(s.numpy(), n, atol=1.e-13)
        for name, x in q.coordinates(s).items():
            np.testing.assert_allclose(x.numpy(), expected[name], atol=2.e-14, rtol=1.e-13)
        target = run.completed(a, 0, np.arange(24), "cpu")
        pred = pm.target(target, pm.target_scale(target[:19]))
        np.testing.assert_allclose(pred.numpy(), audit.teacher(a, 0, 19)[0], atol=1.e-13)

    def test_intermediate_future_and_peer_not_observable(self):
        c = camera()
        current = run.observe(c, 0, np.arange(5), "cpu")
        c["0"][:, 6:10] = np.nan
        c["raw"][:, 6:10] = np.nan
        c["0"][5:] = np.nan
        c["raw"][5:] = np.nan
        after = run.observe(c, 0, np.arange(5), "cpu")
        a, b = (q.coordinates(current.scales()) for q in (current, after))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        with self.assertRaises(ValueError):
            run.observe(c, 0, np.arange(6), "cpu")

    def test_order_is_not_a_sum(self):
        x = torch.zeros(2, 5, 192, dtype=torch.double)
        x[0, 1, 1], x[0, 2, 2] = 1., 2.
        x[1] = x[0, [0, 2, 1, 3, 4]]
        key = pm.memory(x)
        self.assertGreater(float((key[0]-key[1]).norm()), .1)
        self.assertTrue(torch.equal(pm.memory(x, "sum")[0], pm.memory(x, "sum")[1]))
        torch.testing.assert_close(key.flip(0), pm.memory(x, "swap"))
        torch.testing.assert_close(key.norm(dim=-1), torch.ones(2, dtype=torch.double))
        self.assertEqual(key.untyped_storage().nbytes(), 2*193*8)

    def test_other_queries_and_unsubmitted_teacher_do_not_change_one_decision(self):
        own, peer = camera(), camera()
        fixed = np.arange(16)
        scale = run.observe(own, 0, fixed, "cpu").scales()
        x = run.observe(own, 0, fixed, "cpu").coordinates(scale)["ring"]
        target = run.completed(peer, 0, fixed, "cpu")
        model = pm.Statistics.include(x, pm.target(target, pm.target_scale(target))).solve()

        def decide():
            batch = run.observe(own, 0, np.arange(24), "cpu").coordinates(scale)
            p = model(batch["ring"])
            z = pm.augment(batch["pair"], p)
            return p[16], run.nearest(z.numpy(), 16)[0]

        expected, neighbors = decide()
        peer["0"][16:] = np.nan
        own["0"][17:] *= -1.e5
        own["raw"][17:] += 77.
        pred, actual = decide()
        self.assertTrue(torch.equal(expected, pred))
        np.testing.assert_array_equal(actual, neighbors)

    def test_prequential_moments_match_full_window_and_never_mutate(self):
        rng = np.random.default_rng(193)
        x = torch.from_numpy(rng.normal(size=(19, 40)))
        y = torch.from_numpy(rng.normal(size=(19, 6)))
        prior = pm.Statistics.include(x[:9], y[:9])
        a = prior.solve()(x)
        updated = pm.Statistics.include(x[9:], y[9:], prior)
        self.assertTrue(torch.equal(a, prior.solve()(x)))
        w, b = audit.coefficients(x.numpy(), y.numpy())
        np.testing.assert_allclose(updated.solve()(x).numpy(), x.numpy()@w+b, atol=2.e-12)
        self.assertEqual(updated.nbytes(), (40+6+1600+240)*8)
        self.assertEqual(updated.count, 19)
        with self.assertRaises(ValueError):
            pm.Statistics.include(x[:, :3], y, updated)

    def test_retained_distance_and_stable_tie(self):
        rng = np.random.default_rng(991)
        x = torch.from_numpy(rng.normal(size=(21, 8)))
        p = torch.from_numpy(rng.normal(size=(21, 13)))
        z = pm.augment(x, p)
        torch.testing.assert_close(torch.pdist(z).square(), torch.pdist(x).square()+torch.pdist(p).square())
        z[:3] = 0.
        z[-1] = 0.
        reference = audit.recover(z.numpy(), 12)
        np.testing.assert_array_equal(run.nearest(z.numpy(), 12), reference)
        np.testing.assert_array_equal(reference[-1, :3], [0, 1, 2])

    def test_both_views_are_committed_before_updates(self):
        events = []
        def learn(a, b, w, ix, old):
            events.append(("learn", a, tuple(ix)))
            return (old or 0)+len(ix)
        def choose(a, w, k, e, ids, cut, old):
            events.append(("choose", a, tuple(ids[cut:])))
            self.assertEqual(e, old)
            self.assertEqual(cut, 8)
            self.assertTrue(np.array_equal(ids[:cut], np.arange(8)))
            return True
        log, models = run.prequential(np.arange(16), 8, 16, run.stream_keys([0]), learn, choose)
        self.assertEqual([x[0] for x in events], ["learn"]*2+(["choose"]*2+["learn"]*2)*2)
        self.assertEqual(list(log), ["8", "12"])
        self.assertEqual(list(models.values()), [16, 16])

    def test_negative_teacher_and_degenerate_input(self):
        ids = np.repeat([1, 2, 3], [3, 6, 5])
        order = run.shuffle(ids)
        self.assertTrue((ids[order] != ids).all())
        np.testing.assert_array_equal(order, audit.shifted(ids))
        with self.assertRaises(ValueError):
            run.shuffle(np.array([0, 0, 0, 1]))
        with self.assertRaises(ValueError):
            pm.rms(torch.zeros(8, 192))

    def test_matched_ridge_is_the_zero_memory_limit(self):
        c = camera()
        inputs = run.observe(c, 0, np.arange(24), "cpu")
        x = inputs.coordinates(inputs.scales())
        zero = x["ring"].clone()
        zero[:, 384:] = 0.
        y = x["raw"][:, :3]
        def estimate(z):
            return pm.Statistics.include(z[:16], y[:16]).solve()(z[16:])
        torch.testing.assert_close(estimate(zero), estimate(x["ridge_matched"]), rtol=1.e-12, atol=1.e-12)
        self.assertFalse(torch.equal(x["swap_fit"], x["ring"]))
        self.assertTrue(torch.equal(x["swap_fit"], x["swap"]))


if __name__ == "__main__":
    unittest.main()
