"""Causal online order selection and inversion on synthetic two-axis controls."""
import unittest

import numpy as np

from mqr.jepa import response_order as ro


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(523476)
        self.u = self.rng.uniform(-.75, .75, (4, 25, 2))
        self.n = np.array([17, 25, 21, 24])
        self.full = np.full(4, 12)

    def test_state_energy_and_prefix(self):
        for p in (0., .25, .75, .9):
            h = ro.features(self.u, p, 4)
            self.assertTrue(np.array_equal(h[:, :, :6], ro.features(self.u, p, 2)))
            before = h[:, :-1, 2:].reshape(4, 24, 4, 2)
            v = self.u[:, :-1].copy()
            for j in range(4):
                v = p*v-np.sqrt(1.-p*p)*before[:, :, j]
            energy = (h[:, :-1]**2).sum(-1)
            later = (h[:, 1:, 2:]**2).sum(-1)+(v**2).sum(-1)
            np.testing.assert_allclose(energy, later, atol=2.e-14)
        h = ro.features(self.u, 0., 4)
        for j in range(1, 5):
            np.testing.assert_array_equal(h[:, j:, 2*j:2*j+2], (-1.)**(j-1)*self.u[:, :-j])

    def test_append_does_not_change_response(self):
        m = ro.Slot(1, .5, self.rng.normal(size=(6, 2)))
        more = ro.Slot(1, .5, np.vstack((m.beta, np.zeros((2, 2)))))
        np.testing.assert_allclose(ro.predict(m, self.u), ro.predict(more, self.u), atol=1.e-15)
        np.testing.assert_array_equal(more.remove_last().beta, m.beta)
        with self.assertRaises(ValueError):
            m.beta[0] = 0.

    def test_requires_fresh_support_and_confirmation(self):
        a = ro.Bank("grow")
        x = self.u[:, :12]
        y = np.pad(x[:, :-1], ((0, 0), (1, 0), (0, 0)))
        self.assertEqual(a.choose(x, y, self.full).used.version, 0)
        self.assertEqual(a.highest, 0)
        with self.assertRaises(ValueError):
            a.choose(x, y, self.full)
        support = ro.fit_profiles(x, y, self.full, *a.search, 1, device="cpu")
        a.stage(support)
        self.assertEqual(a.active, 0)
        test = self.rng.uniform(-.5, .5, x.shape)
        held = np.pad(test[:, :-1], ((0, 0), (1, 0), (0, 0)))
        r = a.choose(test, held, self.full)
        self.assertTrue(r.grew and r.used.version == 1 and r.used.depth == 1)
        self.assertEqual(a.search[0], (0, 1, 2))

    def test_recall_requires_dormancy(self):
        a = ro.Bank("grow")
        x = self.u[:, :12]
        y = -x
        for measurements in (y, y, x):
            a.choose(x, measurements, self.full)
            a.stage(ro.fit_profiles(x, measurements, self.full, *a.search, a.completed+1, device="cpu"))
        r = a.choose(x, y, self.full)
        self.assertTrue(r.was_dormant)
        self.assertEqual((r.used.version, r.without_recall.version), (1, 0))

    def test_no_hallucinated_feedback(self):
        short = np.full(4, 3)
        a = ro.Bank("grow")
        self.assertIs(a.choose(self.u[:, :12], -self.u[:, :12], short).used, ro.IDENTITY)
        changed = self.u.copy()
        for i, n in enumerate(self.n):
            changed[i, n:] = self.rng.uniform(50, 100, changed[i, n:].shape)
        x = ro.fit_profiles(self.u, self.u, self.n, *a.search, 1, device="cpu")
        other = ro.fit_profiles(changed, changed*2-self.u, self.n, *a.search, 1, device="cpu")
        for m,n in zip(x, other):
            np.testing.assert_array_equal(m.beta, n.beta)
        score = ro.score(self.u, changed, self.n)
        np.testing.assert_array_equal(score, 0.)

    def test_response_superposition_and_inversion(self):
        beta = np.array([[.7, .15], [-.15, .7], [.15, .01], [-.01, .15]])
        model = ro.Slot(1, .75, beta)
        past, v = self.u[:2]
        u = ro.correct(model, past, v)
        self.assertLessEqual(abs(u).max(), 1.)
        self.assertTrue(np.array_equal(ro.correct(ro.IDENTITY, past, v), v))
        h, b = ro.linear_map(model, past, 25)
        def metric(q):
            independent = ro.predict(model, np.vstack((past, q))[None])[0, 25:]
            np.testing.assert_allclose(independent.ravel(), h@q.ravel()+b, atol=1.e-12)
            r = independent-v
            return (r*r).sum()+.25*(r.cumsum(0)**2).sum()+.08*((q-v)**2).sum()
        self.assertLess(metric(u), metric(v))

    def test_no_switch_under_identity_and_bound(self):
        a = ro.Bank("grow")
        for j in range(12):
            r = a.choose(self.u[:, :12], self.u[:, :12], self.full)
            self.assertEqual(r.used.version, 0)
            self.assertEqual(a.highest, 0)
            a.stage(ro.fit_profiles(self.u, self.u, self.n, *a.search, j+1, device="cpu"))
            self.assertLessEqual(len(a.stored), ro.LIMIT+1)
        self.assertEqual(len(a.stored), 1)

    def test_singleton_change_is_not_evidence(self):
        self.assertFalse(ro.superior(.0001, .0008))
        self.assertFalse(ro.superior(.190, .2))
        self.assertTrue(ro.superior(.17, .2))
        with self.assertRaises(ValueError):
            ro.Bank("grow").stage(())
        with self.assertRaises(ValueError):
            ro.Bank("grow").choose(self.u, self.u, self.n)


if __name__ == "__main__":
    unittest.main()
