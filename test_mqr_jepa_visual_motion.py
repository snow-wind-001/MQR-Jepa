"""Offline checks for inference causality and constrained motion fitting."""
import unittest

import numpy as np

from mqr.jepa.visual_motion import (IDX, VARIANTS, MotionInputs, OnlineMotion, basis,
                                    cayley_step, skew_fit)
from experiments.mqr_jepa_real_pusht import windows, negative_commands


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(823)
        self.center, self.axes = basis(self.rng.normal(size=(128, 9)), 4)
        self.current = self.rng.normal(size=(32, 9))
        self.u = self.rng.normal(size=(32, 5, 2))
        self.future = self.rng.normal(size=(32, 5, 9))
        self.y = self.rng.normal(size=(32, 5, 9))

    def fit(self, active=True):
        model = OnlineMotion(self.center, self.axes, use_predictor=active)
        inp = MotionInputs(self.current, self.u, self.future if active else None)
        pred = model.predict(inp)
        for v in pred.values():
            np.testing.assert_array_equal(v, self.current[:, None, :].repeat(3, 1))
        model.observe(self.y)
        model.freeze()
        return model

    def test_same_command_preserves_distances_and_reverse(self):
        x, y = self.rng.normal(size=(2, 32, 6))
        b = self.rng.normal(size=x.shape)
        g = self.rng.normal(size=(32, 6, 6))
        skew = g-g.transpose(0,2,1)
        x1, y1 = (cayley_step(t, skew, b) for t in (x, y))
        np.testing.assert_allclose(np.linalg.norm(x-y, axis=1), np.linalg.norm(x1-y1, axis=1), atol=1e-13)
        np.testing.assert_allclose(cayley_step(x1, -skew, -b), x, atol=1e-13)
        with self.assertRaises(ValueError):
            cayley_step(x, g, b)

    def test_fit_matches_explicit_constrained_least_squares(self):
        k, m = 4, 11
        x = self.rng.normal(size=(40,m))
        y = self.rng.normal(size=(40,k))
        beta = skew_fit(x.T@x, x.T@y)
        mats = []
        for a in range(2):
            for i,j in zip(*np.triu_indices(k, 1)):
                g = np.zeros_like(beta)
                g[a*k+i, j], g[a*k+j, i] = 1., -1.
                mats.append(g)
        for i in range(2*k, m):
            for j in range(k):
                g = np.zeros_like(beta)
                g[i,j] = 1.
                mats.append(g)
        design = np.concatenate((x, np.diag(np.sqrt(.05*np.square(x).sum(0)))))
        a = np.column_stack([(design @ g).ravel() for g in mats])
        b = np.concatenate((y, np.zeros_like(beta))).ravel()
        coeff = np.linalg.lstsq(a, b, rcond=None)[0]
        np.testing.assert_allclose(beta, np.einsum("i,ijk->jk", coeff, mats), atol=1e-13)

    def test_horizon_isolation_permutation_and_complement(self):
        model = self.fit()
        original = model.predict(MotionInputs(self.current, self.u, self.future))
        self.assertEqual(set(original), set(VARIANTS))
        for t,h in enumerate(IDX[:-1]):
            cmd, p = self.u.copy(), self.future.copy()
            cmd[:, h+1:] += 9.
            p[:, h+1:] *= -10.
            changed = model.predict(MotionInputs(self.current, cmd, p))
            for name in VARIANTS:
                np.testing.assert_array_equal(original[name][:, :t+1], changed[name][:, :t+1])
        np.testing.assert_array_equal(original["ring"][:, 0], original["swap"][:, 0])
        self.assertGreater(np.linalg.norm(original["ring"]-original["swap"]), 1e-3)
        perp = np.eye(9)-self.axes@self.axes.T
        np.testing.assert_allclose((original["ring"]-self.current[:,None])@perp, 0., atol=1e-12)

    def test_no_predictor_and_idle(self):
        model = self.fit(False)
        with self.assertRaises(ValueError):
            model.predict(MotionInputs(self.current, self.u, self.future))
        pred = model.predict(MotionInputs(self.current, self.u*0., None))
        for p in pred.values():
            np.testing.assert_array_equal(p, self.current[:,None].repeat(3, 1))

    def test_stream_commit_and_freeze(self):
        m = OnlineMotion(self.center, self.axes, use_predictor=True)
        with self.assertRaises(RuntimeError):
            m.observe(self.y)
        inp = MotionInputs(self.current, self.u, self.future)
        m.predict(inp)
        for op in (lambda:m.predict(inp), m.freeze):
            with self.assertRaises(RuntimeError):
                op()
        with self.assertRaises(ValueError):
            m.observe(self.y[:, :3])
        m.observe(self.y)
        m.freeze()
        before = m.gram.copy()
        m.predict(inp)
        with self.assertRaises(RuntimeError):
            m.observe(self.y)
        np.testing.assert_array_equal(before, m.gram)

    def test_window_boundaries_and_diagnostic_actions(self):
        a, idx = windows(np.array([90,51,76,77,60,90]), (1,5))
        np.testing.assert_array_equal(a, [[1,0],[2,0],[2,25],[3,0],[3,25],[4,0]])
        self.assertEqual(idx[0, 0], 90)
        self.assertEqual(idx[2, -1], 216)
        cmd = np.broadcast_to(a[:, 0, None, None], (6,10,10)).astype(float)
        stats = np.array([[1,2],[2,4]])
        wrong = negative_commands(cmd, stats, a[:,0])
        for v in wrong.values():
            np.testing.assert_array_equal(v[:, :5], cmd[:, :5])
        self.assertTrue(np.all(wrong["wrong"][:,5:] != cmd[:,5:]))
        np.testing.assert_array_equal(wrong["zero"][:,5:], -.5)
        with self.assertRaises(ValueError):
            windows(np.array([50,100]), (0,2))


if __name__ == "__main__":
    unittest.main()
