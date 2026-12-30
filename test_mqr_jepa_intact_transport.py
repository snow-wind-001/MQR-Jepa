"""Control-space invariants for the two-plan E1 intervention."""
from __future__ import annotations

from dataclasses import asdict
import unittest

import numpy as np
import torch

from analysis.mqr_jepa_intact_transport import reconstruct, summarize
from mqr.jepa.intact_transport import (
    MotionWriter, PathSummary, PlanTransport, PrimitiveRotation, TRANSPORT_MODES, TransportConfig,
)


def segment(start, end, u):
    return PathSummary(start, end, end, end-start, u, u)


def write_plan(memory, slots, start, end, physical):
    memory.begin(start, end, 5)
    raw = physical[:, None].expand(-1, 25, -1)
    commands = ((raw-memory.mean)/memory.scale).reshape(len(start), 5, -1)
    for j in range(5):
        memory.write(start+(end-start)*((j+1)/5.), commands[:, j])
    log = {"forecast_bytes": 0}
    return commands, memory.finish(commands, slots, log), log


class TransportTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8131)
        self.theta = torch.tensor([.36, -.25, .18], dtype=torch.float64)
        self.x = torch.tensor([[1., 0.]], dtype=torch.float64).expand(len(self.theta), -1)
        self.q = torch.stack([self.theta.cos(), self.theta.sin()], 1)

    def test_exact_planar_linear_case_and_inverse(self):
        a = segment(self.x*0, self.x, self.x)
        b = segment(self.q, self.x, self.x-self.q)
        for mode in TRANSPORT_MODES:
            sign = -1 if mode == "transport_reverse" else 1
            fit = PrimitiveRotation.fit(a, b, TransportConfig(mode, gain=1.))
            torch.testing.assert_close(fit.angle[:, 0], sign*self.theta.abs())
            if sign > 0:
                torch.testing.assert_close(fit.apply(self.q[:, None])[:, 0], self.x)
            raw = torch.randn(3, 25, 2, dtype=torch.float64)
            torch.testing.assert_close(fit.apply(raw).norm(dim=-1), raw.norm(dim=-1))

    def test_degenerate_motion_is_rejected_without_nan(self):
        a = segment(self.x*0, self.x, self.x)
        b = segment(self.q, self.x, self.x)
        for mode in TRANSPORT_MODES:
            fit = PrimitiveRotation.fit(a, b, TransportConfig(mode))
            self.assertFalse(fit.accepted.any())
            u = torch.randn(3, 25, 2, dtype=torch.float64)
            self.assertTrue(torch.equal(fit.apply(u), u))

    def test_physical_scale_partial_slots_and_zero_gain(self):
        for mode in TRANSPORT_MODES:
            for gain in (0., 1.):
                bank = PlanTransport(TransportConfig(mode, gain=gain),
                                     [.34, -.27], [2., .5])
                original, result, first_log = write_plan(bank, [3, 7, 9], self.x*0, self.x, self.x)
                self.assertTrue(torch.equal(original, result))
                self.assertGreater(first_log["transport_state_bytes"], 0)
                idx = [2, 0]
                q, g = self.q[idx], self.x[idx]
                second, changed, log = write_plan(bank, [9, 3], q, g, g-q)
                before, after = bank.raw(second), bank.raw(changed)
                torch.testing.assert_close(before.norm(dim=-1), after.norm(dim=-1))
                self.assertEqual(log["nonzero_updates"], 2 if gain else 0)
                if gain:
                    signs = 1 if mode == "transport_reverse" else -1
                    torch.testing.assert_close(torch.tensor(log["signed_primitive_rotation"], dtype=q.dtype),
                                               signs*self.theta[idx])
                    self.assertFalse(torch.equal(changed, second))
                else:
                    self.assertTrue(torch.equal(changed, second))
                with self.assertRaisesRegex(ValueError, "two complete"):
                    bank.begin(q, g, 5)

    def test_yaw_and_grip_do_not_mix_with_translation(self):
        mu = [.34, -.27, .031, .095, -.1]
        sigma = [2., .5, 1., 2., .5]
        bank = PlanTransport(TransportConfig("transport_ring"), mu, sigma)
        cmds = torch.cat((self.x, self.x[:, :1]*0, self.q*4.5), dim=1)
        write_plan(bank, [3, 4, 5], self.x*0, self.x, cmds)
        cmds[:, :2] = self.x-self.q
        initial, changed, log = write_plan(bank, [3, 4, 5], self.q, self.x, cmds)
        self.assertEqual(log["transport_axes"], 3)
        self.assertTrue(torch.equal(initial.view(-1, 5)[:, 3:], changed.view(-1, 5)[:, 3:]))
        self.assertFalse(torch.equal(initial, changed))
        u = bank.raw(initial)[..., :3]
        v = bank.raw(changed)[..., :3]
        torch.testing.assert_close(u.norm(dim=-1), v.norm(dim=-1))

    def test_order_control_and_relabelled_episode(self):
        z, g = torch.randn(2, 4, 12, dtype=torch.float64)
        commands = torch.randn(5, 4, 5, 2, dtype=z.dtype)
        deltas = torch.randn(5, 4, 12, dtype=z.dtype)
        results = {}
        for mode in TRANSPORT_MODES:
            writer = MotionWriter(z, g, 2, mode)
            with self.assertRaisesRegex(ValueError, "complete"):
                writer.seal()
            for d, u in zip(z+deltas.cumsum(0), commands):
                writer.write(d, u)
            results[mode] = writer.seal()
            if mode != "transport_sum":
                joint = writer.path.h.square().sum(1)+writer.path.s[:, 0].square()
                torch.testing.assert_close(joint, torch.ones_like(joint), rtol=0, atol=2e-14)
        a,b = results["transport_ring"], results["transport_swap"]
        torch.testing.assert_close(a.raw_sum, b.raw_sum)
        torch.testing.assert_close(a.end, b.end)
        self.assertFalse(torch.equal(a.motion, b.motion))
        self.assertEqual(a.nbytes(), b.nbytes())
        m = PlanTransport(TransportConfig("transport_ring"), [0., 0.], [1., 1.])
        write_plan(m, [2, 3, 4], self.x*0, self.x, self.x)
        with self.assertRaisesRegex(ValueError, "New episode"):
            write_plan(m, [1, 2, 3], self.q, self.x, self.q)

    def test_reconstruct_from_identity_in_numpy_including_3d(self):
        for width in (2, 5):
            mu = torch.arange(width, dtype=torch.float64)/10
            sigma = 1.+mu
            forecast = torch.randn(2, 4, 7, 17, dtype=torch.float64)
            forecast[1, :, 1] = forecast[0, :, 1]
            plans = torch.randn(2, 4, 5, width*5, dtype=torch.float64)
            for mode in TRANSPORT_MODES:
                m = PlanTransport(TransportConfig(mode), mu, sigma)
                for trace, commands in zip(forecast, plans):
                    m.begin(trace[:, 0], trace[:, 1], 5)
                    for t in range(5):
                        m.write(trace[:, 2+t], commands[:, t])
                    log = {"forecast_bytes": 0}
                    final = m.finish(commands, [2, 3, 4, 5], log)
                axes = m.axes
                raw = [m.raw(p).numpy()[:, :, :axes] for p in plans]
                for i in range(4):
                    valid, angle, fixed, signed = reconstruct(
                        *forecast[:, i].numpy(), raw[0][i], raw[1][i], asdict(m.config))
                    self.assertEqual(valid, log["accepted"][i])
                    self.assertAlmostEqual(angle, log["rotation_angle"][i], places=11)
                    np.testing.assert_allclose(fixed, m.raw(final)[i, :, :axes].numpy(),
                                               rtol=1e-11, atol=1e-11)
                    if axes == 2:
                        self.assertAlmostEqual(signed, log["signed_primitive_rotation"][i], places=11)

    def test_angle_audit_counts_abstentions_and_overshoot(self):
        sample = [{"angles_deg": [4., 20., 42., -5., 0.], "accepted": 4}]
        out = summarize(sample, "cw20", 2)
        self.assertEqual(out["closer_than_zero"], 2)
        self.assertEqual(out["correct_direction"], 3)
        self.assertEqual(out["replanned"], 5)
        self.assertEqual(summarize(sample, "ccw20", 2)["correct_direction"], 1)
        self.assertNotIn("mae_deg", summarize(sample, "lag1", 2))

    def test_reconstruction_rejects_tiny_sum_of_block_means(self):
        first = np.zeros((7, 2))
        first[1:] = [1., 0.]
        second = first.copy()
        second[0] = [.8, .5]
        a = np.tile([1e-7, 0.], (25, 1))
        b = np.tile([0., 1.], (25, 1))
        for mode in ("transport_endpoint", "transport_goal", "transport_command"):
            valid, angle, raw, _ = reconstruct(first, second, a, b, asdict(TransportConfig(mode)))
            self.assertFalse(valid)
            self.assertEqual(angle, 0.)
            np.testing.assert_array_equal(raw, b)

    def test_raw_command_control_does_not_depend_on_forecasts(self):
        a = segment(self.x*0, self.x, self.x)
        b = segment(self.q, self.x, self.x-self.q)
        for mode in ("transport_goal", "transport_command"):
            cfg = TransportConfig(mode)
            first = PrimitiveRotation.fit(a, b, cfg)
            a.end, b.end = torch.randn_like(self.x), torch.randn_like(self.x)
            a.motion = b.motion = a.command = b.command = torch.zeros_like(self.x)
            replay = PrimitiveRotation.fit(a, b, cfg)
            self.assertTrue(torch.equal(first.angle, replay.angle))


if __name__ == "__main__":
    unittest.main()
