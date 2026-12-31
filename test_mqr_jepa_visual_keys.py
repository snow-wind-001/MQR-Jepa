"""Synthetic tests for memory refits. No dataset, GPU or network required."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_visual_keys as audit
from experiments import mqr_jepa_visual_keys as fit
from mqr.jepa import visual_keys as keys
from test_mqr_jepa_visual_port import dataset, history


class FeedbackTests(unittest.TestCase):
    def test_key_normalization_prefixes_and_order(self) -> None:
        q = keys.events(history())
        changed = q.clone()
        changed[:, 3:] += 7.
        for kind in ("ring", "sum", "swap", *audit.NEW):
            h = keys.prefixes(q, kind)
            self.assertEqual(h.shape[2], 971 if kind in ("full", "lag") else 195)
            torch.testing.assert_close(h.norm(dim=-1), torch.ones_like(h[:, :, 0]), rtol=0., atol=2.e-15)
            self.assertTrue(torch.equal(h[:, :3], keys.prefixes(changed, kind)[:, :3]))
        self.assertFalse(torch.equal(keys.prefixes(q, "full"), keys.prefixes(q, "lag")))
        with self.assertRaises(ValueError):
            keys.prefixes(q[:, :1], "decay")
        with self.assertRaises(ValueError):
            keys.prefixes(q, "unknown")

    def test_all_feedback_keys_and_training_slices(self) -> None:
        table = dataset()
        x, _, _ = fit.training_inputs(table, "cpu")
        check = audit.training_signatures(table, "cpu")
        for key in keys.KEYS:
            self.assertLess(check[key]["max_error"], 1.e-7)
            self.assertEqual(check[key]["digest"], fit.digest(x[key].beta.numpy()))
            self.assertTrue(torch.equal(x[key].issued, x["time"].issued))
        self.assertEqual(x["offline"].beta.count_nonzero(), 0)
        self.assertEqual(len({v["digest"] for v in check.values()}), len(keys.KEYS))

    def test_key_retrieval_does_not_see_future_or_measured_endpoint(self) -> None:
        raw = dataset()
        h = fit.training.observed(raw, 0, "cpu")
        raw["commands"][:, 25:] = np.nan
        raw["codes"][:, 25] += 1.
        raw["codes"][:, 26:] = np.nan
        raw["predictions"][:, 1:] = np.nan
        different = fit.training.observed(raw, 0, "cpu")
        torch.manual_seed(28)
        net = fit.vp.Observer("ring")
        for key in keys.KEYS:
            a, b = keys.features(h, key), keys.features(different, key)
            self.assertTrue(torch.equal(a.beta, b.beta))
            self.assertFalse(torch.equal(net.estimate(a).current, net.estimate(b).current))
            self.assertTrue(torch.equal(net.estimate(b).path[:, -1], net.estimate(b).current))
        with self.assertRaises(ValueError):
            keys.features(h, "incorrect")

    def test_matched_initialization_and_ordinary_recursion(self) -> None:
        table = dataset()
        x, u, y = fit.training_inputs(table, "cpu")
        reference = audit.ref.history(table)
        original = {}
        for label, (kind, key) in keys.VARIANTS.items():
            net = fit.training.create(kind, 0, x[key], y)
            code = fit.archive.hashes(net)
            self.assertEqual(code, original.setdefault(kind, code), label)
            w = fit.archive.state(net)
            state = audit.estimate(reference, w, kind, key)
            short = audit.ref.local(reference["measured"], u[:8].double().numpy(), w, state, kind)
            with torch.no_grad():
                m, yhat = net(x[key].select(torch.arange(8)), u[:8])
            for k in m._fields:
                np.testing.assert_allclose(getattr(m, k).numpy(), state[k], atol=1.e-6, rtol=1.e-5)
            np.testing.assert_allclose(yhat.numpy(), short, atol=1.e-6, rtol=1.e-5)

    def test_comparisons_count_sources_once_and_keep_zeros(self) -> None:
        values = {k: [np.zeros((9, 2)), np.ones((9, 2))] for k in ("ring", *keys.VARIANTS)}
        pairs = audit.contrasts(values, 1)["comparisons"]
        self.assertEqual(len(pairs), 24)
        self.assertTrue(all(q["p"] == q["holm"] == 1. for q in pairs.values()))
        del values["sum"]
        with self.assertRaises(ValueError):
            audit.contrasts(values, 1)


if __name__ == "__main__":
    unittest.main()
