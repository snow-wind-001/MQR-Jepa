"""Offline invariants for the INTACT Direct memory adapter."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from mqr.jepa.intact_ring import PATH_MODES, DirectRingMixin, PathMemory, PlanTrace, PlaneUpdate, RingConfig
from mqr.jepa.intact_motor import MOTOR_MODES, MotorTrace, random_contrasts


class PlaneTests(unittest.TestCase):
    def test_only_interior_memory_writes_swapped(self):
        torch.manual_seed(921)
        delta = torch.randn(5, 3, 8, dtype=torch.float64)
        def start():
            return PathMemory.start(delta[0], delta[1], 5)
        memories = []
        for mode, order in (("path_ring", [0, 1, 2, 3, 4]), ("path_swap", [0, 2, 1, 3, 4])):
            mem, reference = start(), start()
            for i, row in enumerate(delta):
                mem.write_block(row, mode, i, 5)
                reference.write(delta[order[i]], "path_ring")
            torch.testing.assert_close(mem.h, reference.h)
            torch.testing.assert_close(mem.s, reference.s)
            self.assertEqual(mem.pending.count_nonzero(), 0)
            memories.append(mem)
        self.assertEqual(memories[0].nbytes(), memories[1].nbytes())
        self.assertGreater(float((memories[0].h - memories[1].h).norm()), .01)

    def test_shared_axis_noncommutativity_silence_inverse_and_norm(self):
        x, y = torch.eye(2, dtype=torch.float64).split(1)
        def encode(rows, mode):
            path = PathMemory.start(torch.zeros_like(x), x, 5)
            for row in rows:
                path.write(row, mode)
            return torch.cat((path.h, path.s), dim=-1)
        zero = torch.zeros_like(x)
        direct = encode([x, y], "path_ring")
        self.assertGreater(float((direct - encode([y, x], "path_ring")).norm()), .3)
        torch.testing.assert_close(direct, encode([x, zero, y, zero], "path_ring"), rtol=0, atol=0)
        torch.testing.assert_close(encode([x, y], "path_sum"), encode([y, x], "path_sum"))
        torch.testing.assert_close(encode([x, y, -y, -x], "path_ring"), encode([], "path_ring"))
        torch.manual_seed(204)
        path = PathMemory.start(torch.zeros(7, 32, dtype=x.dtype), torch.randn(7, 32, dtype=x.dtype), 5)
        for row in torch.randn(512, 7, 32, dtype=x.dtype):
            path.write(row, "path_ring")
        norm = path.h.square().sum(1, keepdim=True) + path.s.square()
        torch.testing.assert_close(norm, torch.ones_like(norm), atol=2e-13, rtol=0.)

    def test_temporal_subspaces_and_shared_ridge(self):
        torch.manual_seed(218)
        data = torch.randn(3, 5, 13, dtype=torch.float64)
        error = torch.randn(3, 9, dtype=data.dtype)
        phase = torch.arange(4, -1, -1, dtype=data.dtype) * (2*math.pi/5)
        dc = torch.ones_like(phase) / math.sqrt(5.)
        harmonic = torch.stack([dc, phase.cos()*math.sqrt(.4), phase.sin()*math.sqrt(.4)])
        before = torch.get_rng_state()
        random = torch.cat([dc[None], random_contrasts(5).T])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        sizes = []
        for mode, basis in (("motor_ring", harmonic), ("motor_random", random)):
            torch.testing.assert_close(basis @ basis.T, torch.eye(3, dtype=data.dtype))
            mem = MotorTrace.start(data[:, 0, :9], data[:, 0, 9:], 5, mode)
            for row in data.unbind(1):
                mem.write(row[:, :9], row[:, 9:])
            ref = basis @ data
            torch.testing.assert_close(torch.cat(mem.basis(), -1), ref)
            energy = data[:, :, :9].square().sum((1, 2))
            torch.testing.assert_close(mem.raw_energy, energy)
            z, a = ref.split([9, 4], -1)
            eye = torch.eye(3, dtype=data.dtype)
            coeff = torch.linalg.solve(z @ z.mT + .01 * energy[:, None, None] * eye, z @ error.unsqueeze(-1))
            torch.testing.assert_close(mem.estimate(error)[1], (a.mT @ coeff).squeeze(-1)/5.)
            sizes.append(mem.nbytes())
        self.assertEqual(sizes[0], sizes[1])

    def test_joint_reversal_or_shift_preserves_harmonic_estimator(self):
        torch.manual_seed(91)
        data = torch.randn(2, 5, 12, dtype=torch.float64)
        observed = torch.randn(2, 10, dtype=data.dtype)
        def estimate(rows):
            trace = MotorTrace.start(rows[:, 0, :10], rows[:, 0, 10:], 5, "motor_ring")
            for row in rows.unbind(1):
                trace.write(row[:, :10], row[:, 10:])
            return trace.estimate(observed)
        for other in (data.flip(1), data.roll(2, 1)):
            torch.testing.assert_close(estimate(data), estimate(other))

    def test_motion_secants_and_reverse_control(self):
        torch.manual_seed(710)
        u = torch.randn(4, 5, 2, dtype=torch.float64)
        dz = torch.cat([u, torch.zeros_like(u)], -1)
        drift = torch.tensor([[.2, .1]], dtype=u.dtype).expand(4, -1)
        observed = 5 * torch.cat([drift, torch.zeros_like(drift)], -1)
        traces = {}
        for mode in MOTOR_MODES:
            mem = MotorTrace.start(dz[:, 0], u[:, 0], 5, mode)
            with self.assertRaisesRegex(RuntimeError, "complete"):
                mem.basis()
            for j in range(5):
                mem.write(dz[:, j], u[:, j])
            traces[mode] = mem
            mean, shift, explained = mem.estimate(observed, ridge=1e-9)
            torch.testing.assert_close(mean, u.mean(1))
            if mode in ("motor_ring", "motor_cache", "motor_additive"):
                torch.testing.assert_close(shift, drift, atol=1e-7, rtol=1e-7)
                torch.testing.assert_close(explained, torch.ones_like(explained))
            self.assertEqual(mem.estimate(observed*0)[1].count_nonzero(), 0)
            with self.assertRaises(ValueError):
                mem.write(dz[:, 0], u[:, 0])
        self.assertLess(traces["motor_ring"].nbytes(), traces["motor_cache"].nbytes())
        reverse = MotorTrace.start(dz[:, 0], u[:, 0], 5, "motor_ring")
        for j in range(5):
            reverse.write(dz[:, j], u[:, 4-j])
        for actual, ref in zip(traces["motor_reverse"].basis(), reverse.basis()):
            torch.testing.assert_close(actual, ref)

    def test_minimal_rotation_transports_direction_and_has_inverse(self):
        torch.manual_seed(190)
        x, y, z = torch.randn(3, 10, 13, dtype=torch.float64)
        trace = PlanTrace.start(torch.zeros_like(x), x[:, :2])
        trace.write(x, y[:, :2], 1, "endpoint")
        rot = PlaneUpdate.estimate(trace, y, RingConfig("endpoint", gain=1, max_angle=math.pi))
        norm = lambda u: u / u.norm(dim=-1, keepdim=True)
        torch.testing.assert_close(norm(rot.rotate(x)), norm(y), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(rot.rotate(z).norm(dim=-1), z.norm(dim=-1), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(rot.rotate(rot.rotate(z), inverse=True), z, atol=1e-12, rtol=1e-12)
        for target in (x, -x, torch.zeros_like(x)):
            update = PlaneUpdate.estimate(trace, target, RingConfig("endpoint"))
            torch.testing.assert_close(update.rotate(z), z, atol=0, rtol=0)

    def test_harmonic_write_matches_reversed_order_control(self):
        torch.manual_seed(421)
        increments = torch.randn(5, 2, 13, dtype=torch.float64)
        trace = PlanTrace.start(torch.zeros(2, 13, dtype=torch.float64), increments[0, :, :2])
        other = PlanTrace.start(trace.initial, trace.last_action)
        for a, b in zip(increments, increments.flip(0)):
            trace.write(trace.endpoint + a, a[:, :2], 5, "ring")
            other.write(other.endpoint + b, b[:, :2], 5, "ring")
        torch.testing.assert_close(trace.endpoint, other.endpoint)
        torch.testing.assert_close(trace.real, -other.real)
        torch.testing.assert_close(trace.imag, other.imag)
        self.assertGreater(float(trace.real.norm()), 0.1)
        error = torch.ones_like(trace.endpoint)
        inv = PlaneUpdate.estimate(trace, trace.endpoint + error, RingConfig("reverse"))
        direct = PlaneUpdate.estimate(other, other.endpoint + error, RingConfig("ring"))
        torch.testing.assert_close(inv.rotate(error), direct.rotate(error))


class _Encoder(nn.Module):
    def forward(self, x, **kwargs):
        return SimpleNamespace(last_hidden_state=x[:, None])


class _Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, 3, 8))

    def forward(self, x, a):
        return 0.95 * x + 0.3 * a


class _Actor(nn.Module):
    action_dim = 8

    def action_mean(self, x, intent, previous):
        return 0.8 * intent - 0.1 * previous + 0.1 * x


class DirectContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "UsedCode/JEPA/INTACT-JEPA/jepa.py"
        if not path.exists():
            raise unittest.SkipTest("Optional INTACT-JEPA reference not present")
        spec = importlib.util.spec_from_file_location("intact_reference", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class Adapter(DirectRingMixin, module.JEPA):
            pass

        cls.direct = module.JEPA
        cls.adapted = Adapter

    def setUp(self):
        torch.manual_seed(200)
        deps = dict(encoder=_Encoder(), predictor=_Predictor(), action_encoder=nn.Identity(), intent_actor=_Actor())
        self.base = self.direct(**deps).eval()
        self.ring = self.adapted(**deps).eval()
        self.ring.reset_ring(RingConfig())
        self.data = {k: torch.randn(4, 1, 8) for k in ("pixels", "action", "goal")}
        self.data["_ring_slot"] = torch.arange(4)

    def test_first_plan_and_identity_are_exact_with_private_fields_poisoned(self):
        self.ring.reset_ring(RingConfig("identity"))
        for _ in range(2):
            direct = self.base.get_action(self.data, horizon=5)
            private = {key: torch.full((4, 1, 8), float("nan"))
                       for key in ("goal_action", "state", "goal_state", "seed", "proprio")}
            actual = self.ring.get_action({**self.data, **private}, horizon=5)
            torch.testing.assert_close(direct, actual, rtol=0, atol=0)
            self.data["action"] = direct[:, -1:]
            self.data["pixels"] = torch.randn_like(self.data["pixels"])
        self.assertEqual([x["online_updates"] for x in self.ring.ring_log], [0, 0])

    def test_survivor_reorder_reset_and_real_update(self):
        first = self.ring.get_action(self.data, horizon=5)
        torch.testing.assert_close(first, self.base.get_action(self.data, horizon=5), atol=0, rtol=0)
        self.data["pixels"] += 1.3
        second = {**self.data, "action": first[:, -1:]}
        other = self.ring.get_action(second, horizon=5)
        self.assertGreater(float((other - self.base.get_action(second, horizon=5)).norm()), 1e-3)
        self.ring.reset_ring(RingConfig())
        self.data["pixels"] -= 1.3
        self.ring.get_action(self.data, horizon=5)
        rows = [3, 0]
        self.data["pixels"] += 1.3
        sliced = self.ring.get_action({k: v[rows] for k, v in second.items()}, horizon=5)
        torch.testing.assert_close(sliced, other[rows])
        self.assertEqual([x["online_updates"] for x in self.ring.ring_log], [0, 2])
        self.assertEqual([x["forward_calls"] for x in self.ring.ring_log], [5, 5])

    def test_unexecuted_plan_or_misrouted_slot_is_rejected(self):
        plan = self.ring.get_action(self.data, horizon=5)
        with self.assertRaisesRegex(RuntimeError, "executed"):
            self.ring.get_action({**self.data, "action": plan[:, -1:] + 0.01}, horizon=5)
        with self.assertRaisesRegex(ValueError, "unique"):
            self.ring.get_action({**self.data, "_ring_slot": torch.zeros(4)}, horizon=5)

    def test_motor_and_path_adaptation_start_only_after_real_observation(self):
        direct = self.base.get_action(self.data, horizon=5)
        after = {**self.data, "pixels": self.data["pixels"] + .25, "action": direct[:, -1:]}
        second = self.base.get_action(after, horizon=5)
        for mode in (*MOTOR_MODES, *PATH_MODES):
            self.ring.reset_ring(RingConfig(mode))
            first = self.ring.get_action(self.data, horizon=5)
            torch.testing.assert_close(first, direct, rtol=0., atol=0.)
            acted = self.ring.get_action(after, horizon=5)
            self.assertFalse(torch.equal(acted, second))
            self.assertEqual([r["online_updates"] for r in self.ring.ring_log], [0, 4])
            self.assertEqual([r["forward_calls"] for r in self.ring.ring_log], [5, 5])
            if mode == "path_ring":
                self.assertLess(self.ring.ring_log[-1]["max_path_norm2_error"], 2e-6)
            torch.testing.assert_close(self.ring._trace.last_action, acted[:, -1])
            self.ring.reset_ring(RingConfig(mode))
            self.ring.get_action(self.data, horizon=5)
            ids = [2, 0]
            subset = self.ring.get_action({k: v[ids] for k, v in after.items()}, horizon=5)
            torch.testing.assert_close(subset, acted[ids], atol=2e-5, rtol=2e-5)
            self.ring.reset_ring(RingConfig(mode, gain=0))
            self.ring.get_action(self.data, horizon=5)
            torch.testing.assert_close(self.ring.get_action(after, horizon=5), second, atol=0., rtol=0.)
        self.ring.reset_ring(RingConfig("identity"))
        torch.testing.assert_close(self.ring.get_action(self.data, horizon=5), direct, atol=0., rtol=0.)


if __name__ == "__main__":
    unittest.main()
