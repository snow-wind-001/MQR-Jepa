"""Causal and geometric contracts for the two-horizon JEPA command revision."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_waypoint as audit
from mqr.jepa import waypoint as rule


class CandidateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6143)
        self.u = torch.randn(13, 5, 10, dtype=torch.double)
        self.start = torch.randn(13, 8, dtype=torch.double)
        self.g = torch.randn_like(self.start)

    def test_derivatives_and_independent_projection(self):
        leaves = [x.detach().clone().requires_grad_() for x in self.u.unbind(1)]
        actions = torch.stack(leaves, 1)
        state = self.start
        states = []
        for step in leaves:
            state = (state+step[:, :8]).tanh()
            states.append(state)
        path = rule.temporal.Path(self.start, torch.stack(states, 1), actions)
        d = rule.differentiate(path, self.g, leaves)
        u = self.u.clone().requires_grad_()
        again = [self.start]
        for i in range(5):
            again.append((again[-1]+u[:, i, :8]).tanh())
        z = torch.stack(again, 1)
        loss = .5*(z[:, 1:]-self.g[:, None]).square().sum(2)
        early, ix = loss[:, :4].min(1)
        a, = torch.autograd.grad(loss[:, 4].sum(), u, retain_graph=True)
        b, = torch.autograd.grad(early.sum(), u)
        other = tuple(t.detach().numpy() for t in (loss, ix, a, b))
        top = {k:t.numpy() for k,t in d._asdict().items()}
        events = rule.temporal.events(path)
        for name in rule.METRICS:
            r = rule.protect(events, d, name)
            top.update({name+"_"+k:t.numpy() for k,t in r._asdict().items()})
            if name != "rbf":
                ref = rule.temporal.precondition(a, loss[:, -1], rule.temporal.trace(events, name))
                torch.testing.assert_close(r.nominal, ref.step, rtol=1.e-11, atol=1.e-14)
        errors = audit.verify(top, z.detach().numpy(), self.u.numpy(), other)
        self.assertLess(max(errors.values()), 1.e-12)
        self.assertEqual(audit.report(top)["n"], len(self.u))
        top["ring_protected"][0] *= -2
        with self.assertRaises(ValueError):
            audit.verify(top, z.detach().numpy(), self.u.numpy(), other)

    def test_conflict_collinearity_noninterference_and_cap(self):
        g = torch.randn(12, 5, 25, dtype=torch.double)
        g[0] = 0.
        h = g.clone()
        h[1] = -g[1]
        h[2] = 0.
        h[4:] = torch.randn_like(h[4:])
        e = torch.full((12, 5), 1000., dtype=g.dtype)
        ix = torch.zeros(12, dtype=torch.long)
        q = torch.randn(12, 5, 18, dtype=g.dtype)
        for name in rule.METRICS:
            update = rule.protect(q, rule.Derivatives(e, ix, g, h), name)
            self.assertEqual(update.conflict[:4].tolist(), [False, True, False, False])
            self.assertTrue(torch.equal(update.nominal[~update.conflict], update.protected[~update.conflict]))
            self.assertLess(float(update.protected[:2].abs().max()), 1.e-13)
            self.assertTrue((update.scale[:, 1] <= update.scale[:, 0]).all())
            self.assertLessEqual(float(update.protected.reshape(-1, 5).norm(dim=1).max()), .20+1.e-12)
            for slope in (h, g):
                self.assertLess((update.protected*slope).sum((1, 2)).max().item(), 1.e-12)

    def test_prefix_order_intervention_and_rbf_limit(self):
        q = torch.randn(8, 5, 7, dtype=torch.double)
        initial = rule.metric(q, "ring")
        altered = rule.metric(q, "swap")
        torch.testing.assert_close(initial[:, :2, :2], altered[:, :2, :2], atol=0., rtol=0.)
        self.assertGreater(float((initial-altered).abs().max()), .01)
        scale = .002
        discrepancy = [float((rule.metric(q*x, "ring")-rule.metric(q*x, "rbf")).abs().max())
                       for x in (scale, scale/2)]
        self.assertGreater(discrepancy[0]/discrepancy[1], 15.)
        for name in rule.METRICS:
            self.assertGreaterEqual(torch.linalg.eigvalsh(rule.metric(q, name)).min(), 1.-1.e-12)

    def test_reject_invalid_energy_or_selection(self):
        q = torch.randn(13, 5, 12, dtype=self.u.dtype)
        e = torch.zeros(13, 5, dtype=self.u.dtype)
        ix = torch.zeros(13, dtype=torch.long)
        for bad, wrong in [(e, ix+1), (e-1., ix), (e+np.nan, ix)]:
            with self.assertRaises(ValueError):
                rule.protect(q, rule.Derivatives(bad, wrong, self.u, self.u))


if __name__ == "__main__":
    unittest.main()
