"""Independent trajectory and replay checks without datasets, CUDA or upstream imports."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_temporal_prefix as audit
from analysis import mqr_jepa_temporal_reference as ref
from experiments import mqr_jepa_temporal_prefix as run
from mqr.jepa import temporal_trust as trust


class SmallModel:
    """Same causal window through two implementations, with nonlinear action response."""
    predictor = SimpleNamespace(pos_embedding=torch.empty(1, 3))

    @staticmethod
    def action_encoder(u):
        return u[:, :, :7].tanh()

    @staticmethod
    def predict(z, code):
        return (z + code).cumsum(1).sin()

    def rollout_one_step(self, z, leaf, a, width):
        a = torch.cat((a[:, :-1], leaf[:, None], a[:, -1:]), 1)
        y = self.predict(z[:, -width:], self.action_encoder(a[:, -width-1:-1]))
        return torch.cat((z, y[:, -1:]), 1), a


class TestPrefix(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(173774)
        self.u = rng.normal(size=(7, 5, 10))
        self.z = rng.normal(size=(7, 6, 7))
        self.goal = rng.normal(size=(7, 7))
        self.z[1, 1:] = self.z[1, :1]
        self.u[1] = 0.

    def path(self, z=None, u=None):
        observed = torch.from_numpy(self.z if z is None else z)
        return trust.Path(observed[:, 0], observed[:, 1:], torch.from_numpy(self.u if u is None else u))

    def test_rotation_matches_every_prefix_and_obeys_limits(self):
        events = trust.events(self.path())
        for mode in trust.MODES:
            expected = ref.prefix_features(self.z, self.u, mode)
            states = trust.trace(events, mode).numpy()
            np.testing.assert_allclose(states, expected, rtol=0., atol=1.e-14)
            if mode != "none":
                eigen = np.linalg.eigvalsh(np.eye(5)+states@states.transpose(0, 2, 1))
                self.assertTrue(np.all((eigen >= 1.-1.e-13) & (eigen <= 6.+1.e-13)))

    def test_only_anchored_full_history_has_energy_only_gram(self):
        q = trust.events(self.path())
        q2 = q.clone()
        q2[:, 2] *= -1.
        for mode in ("full", "lag"):
            x, y = (trust.trace(m, mode) for m in (q, q2))
            diff = (x@x.transpose(1, 2) - y@y.transpose(1, 2)).abs().max()
            self.assertEqual(mode == "full", diff.item() < 1.e-12)

    def test_slot_ridge_and_lag_reverse(self):
        slots = [0, 4, 6]
        current = (self.z[:3, ::-1].copy(), self.u[:3, ::-1].copy())
        path = self.path(*current)
        old = self.z, self.u
        betas = {}
        for mode in ("instant", "sum", "full", "lag", "ring", "swap"):
            episode = trust.Episode.store(self.path(), mode)
            for how in trust.FEEDBACK:
                coef, cap, response = ref.readout(old, current, slots, self.goal[:3], mode, how)
                delta = path.prediction[:, -1]-torch.from_numpy(self.goal[:3])
                live, beta, ratio = episode.read(path, slots, delta, how)
                for a,b in ((live, response), (beta, coef), (ratio, cap)):
                    np.testing.assert_allclose(a.numpy(), b, atol=1.e-13, rtol=1.e-13)
                if how == "learn":
                    betas[mode] = coef
        np.testing.assert_allclose(betas["lag"], betas["full"], rtol=0., atol=1.e-14)

    def test_independent_derivative_descent_and_tamper(self):
        model = SmallModel()
        forecasts = ref.prior.graph(model, torch.from_numpy(self.z[:, 0]), torch.from_numpy(self.u)).numpy()
        seen = np.concatenate((forecasts[:, :1], self.goal[:, None], forecasts[:, 1:]), axis=1)
        outputs = run.solve(model, seen, self.u, "cpu")
        tangent = ref.vjp(model, forecasts, self.u, self.goal, np.zeros_like(self.goal), "cpu")
        g = audit.geometry(forecasts, self.u, outputs)
        self.assertEqual(max(g["ring"]["step_difference"]), 0.)
        for mode, plan in outputs.items():
            ref.verify_step(plan, forecasts, self.u, mode, tangent)
            plan["actions"][0, 0, 0] += .01
            with self.assertRaises(ValueError):
                ref.verify_step(plan, forecasts, self.u, mode, tangent)

    def test_effective_action_and_common_stop(self):
        x = np.zeros((3, 25, 2))
        x[0, 1, 0] = 1.
        ref_arm = dict(issued=x, stops=np.array([5, 4, 3]), hits=np.ones(3, bool))
        other = {**ref_arm, "issued":x.copy()}
        other["issued"][:, 1, 0] = [2., -1., 0.]
        other["issued"][2, 3, 0] = 1.
        change = audit.change(ref_arm, other, True)
        self.assertEqual((change["issued"], change["applied"], change["first"]), (2, 1, [0, 2, 0]))
        other["hits"] = np.array([True, True, False])
        with self.assertRaises(ValueError):
            audit.change(ref_arm, other, True)

    def test_cube_only_repeat(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"ring/positions.npy"
            data = np.zeros((2, 25, 7))
            old = run.clips.array(path, data, False)
            sign = run.repeat_positions(path, data + 1.e-11, old)
            rows = {"ring": {"positions":data}}
            audit.audit_cube(root, rows, {"ring":sign})
            with self.assertRaises(ValueError):
                run.repeat_positions(path, data + 1.01e-8, old)
            with self.assertRaises(ValueError):
                audit.audit_cube(root, rows, {"ring":dict(sign, maximum=0.)})


if __name__ == "__main__":
    unittest.main()
