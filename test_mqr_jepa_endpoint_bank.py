"""Causality, version protection and independent impulse transfer checks."""
import unittest

import numpy as np

from analysis import mqr_jepa_endpoint_bank as audit

run = audit.run
bank = run.bank


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(67491)
        self.u = self.rng.uniform(-1., 1., (4, 25, 2))
        first = self.u[:, :-4].sum(1)
        self.y = first @ np.array([[.5, .7], [-.7, .5]])

    def test_port_cascade_agrees_with_explicit_impulse_convolution(self):
        for d in range(5):
            for p in bank.POLES if d else (0.,):
                m = bank.Model(2, d, p, .315, -.257)
                np.testing.assert_allclose(bank.ports.predict(m.slot(), self.u),
                                           audit.delayed(self.u, m.packet()), atol=4.e-15)
                np.testing.assert_allclose(bank.basis(self.u, d, p),
                                           audit.signal(self.u, d, p).sum(1), atol=1.e-14)
                np.testing.assert_allclose(m.slot().beta, audit.slot(m.packet())["beta"], atol=1.e-12)

    def test_support_fit_independent_normal_equations(self):
        y = self.y.copy()
        y[-1] += 14.
        fits = bank.fit(self.u, y, 4, 2, device="cpu")
        for d, fitted in enumerate(fits):
            scores = [audit.fitted(self.u, y, d, p, 2) for p in bank.POLES if d or p == 0.]
            score, model = min(scores, key=lambda x: x[0])
            self.assertAlmostEqual(score, fitted.cost, places=11)
            self.assertLess(audit.discrepancy(fitted.model.packet(), model), 1.e-12)

    def test_other_rows_cannot_change_command_or_history(self):
        banks = {k: bank.Bank(k) for k in bank.BANKS}
        history = {}
        measures = {"q": self.y, "pixels": self.y}
        self.assertEqual(set(run.build(banks, history, self.u, measures)["grow"]), {bank.IDENTITY})
        run.update(banks, history, self.u, measures, "cpu")
        a = run.build(banks, history, self.u, measures)
        changed = self.y.copy()
        changed[1:] += 100.
        q = self.u.copy()
        q[1:] *= -.5
        b = run.build(banks, history, q, dict(q=changed, pixels=changed))
        for k in a:
            self.assertEqual(a[k][0], b[k][0])
        self.assertEqual(banks["grow"].round, 1)
        self.assertEqual(banks["grow"].active, bank.IDENTITY)
        self.assertEqual(len(banks["grow"].accepted), 1)

    def test_no_support_no_new_parameters(self):
        for mode in bank.BANKS:
            b = bank.Bank(mode)
            self.assertEqual(b.query(self.u[:0], self.y[:0]), ([], []))
            self.assertEqual(b.promote(self.u[:0], self.y[:0]), 0)
            b.stage(())
            b.promote(self.u[:1], self.y[:1])
            with self.assertRaises(ValueError):
                b.stage(bank.fit(self.u, self.y, 1, 2, device="cpu"))
            b.stage(bank.fit(self.u[:1], self.y[:1], 1, 2, device="cpu"))
            self.assertEqual([t.model.depth for t in b.pending], [0])

    def test_temporary_endpoint_fit_does_not_change_slot(self):
        prior = bank.Model(7, 2, .25, .7, .4)
        before = prior.packet()
        model = bank.local_adjust(prior, self.u[0], self.y[0])
        audit.discrepancy(model.packet(), audit.adjust(before, self.u[0], self.y[0]))
        self.assertEqual(before, prior.packet())

    def test_prior_versions_reused_only_after_intervening_context(self):
        def row(t, condition, dormant, version):
            data = bank.Model(version, 2, 0., 1., 0.).packet()
            return dict(batch=t, condition=condition, choices=[dict(slot=0, dormant=dormant, **data)],
                        contrasts={"grow-original": {"changed": [1]},
                                   "no_recall-grow": {"changed": [1], "lost": [1], "saved": [0]}})
        a = row(0, "A", False, 1)
        b = row(1, "B", False, 2)
        c = row(2, "A", True, 1)
        self.assertEqual(audit.recalls([a, b, c])["verified"], 1)
        self.assertEqual(audit.recalls([a, c])["verified"], 0)
        c["choices"][0]["real"] = .99
        self.assertEqual(audit.recalls([a, b, c])["verified"], 0)

    def test_empty_stream_and_port_bounds(self):
        self.assertEqual(bank.fit(self.u[:0], self.y[:0], 1, 1, device="cpu"), ())
        for d, p in ((5, .8), (1, 1.), (0, .1)):
            with self.assertRaises(ValueError):
                bank.coefficients(d, p)
        with self.assertRaises(ValueError):
            bank.basis(self.u * 2., 1, 0.)


if __name__ == "__main__":
    unittest.main()
