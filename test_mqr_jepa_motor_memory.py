"""Offline synthetic checks of the causal actuator learner, without environment data."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_motor_reference as ref
from mqr.jepa import motor_memory as m
from mqr.jepa import motor_online as online


def assert_near(x, y, atol=2e-10):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0)


class KernelTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(330)
        self.x, self.plan = [torch.randn((13, 25, 2), dtype=m.FLOAT, generator=g) for _ in range(2)]
        self.y = torch.randn((13, 2), dtype=m.FLOAT, generator=g)

    def test_joint_energy(self):
        old, u = self.x[:, :3], self.plan[:, 0]
        h, v = m.givens(old, u)
        assert_near(h.square().sum(1)+v.square(), old.square().sum(1)+u.square(), 1e-14)
        self.assertGreater((h.norm()-old.norm()).abs().item(), 1e-4)

    def test_recurrence_matches_laguerre_and_filter_impulses(self):
        for kind in m.WIDTH:
            basis = m.Basis(kind, "cpu")
            self.assertEqual(basis.nbytes, ref.table_size(kind))
            h = basis.ingest(self.x)
            expected = ref.transfer(kind)[:25].T @ self.x.numpy()[:, ::-1]
            index = int(kind in ("recent3", "all"))
            assert_near(h.states[:, index:], expected, 5e-13)

    def test_unique_bytes_and_no_lookback(self):
        for kind in ("ring3", "ema", "recent3", "all"):
            b = m.Basis(kind, "cpu")
            h = b.ingest(self.x)
            per_row = 26*16 if kind == "all" else 80
            self.assertEqual(h.nbytes, len(self.x)*per_row)
            self.assertEqual(h.subset(torch.tensor([1, 3])).nbytes, 2*per_row)
            self.assertNotEqual(h.last.untyped_storage().data_ptr(), self.x.untyped_storage().data_ptr())

    def test_independent_identification_and_whole_path_response(self):
        for kind in m.WIDTH:
            b = m.Basis(kind, "cpu")
            h = b.ingest(self.x)
            head = m.fit(h, self.y, ref.R, b)
            cpu = ref.identify(self.x.numpy(), self.y.numpy(), kind)
            self.assertEqual(head.index, cpu.pole)
            assert_near(head.weight, cpu.weights)
            assert_near(m.predict(h, head, b, ref.R), ref.apply(self.x.numpy(), cpu))
            plan = m.revise(h, self.plan, head, b, ref.R)
            assert_near(plan, ref.inverse(self.x.numpy(), self.plan.numpy(), cpu))
            self.assertLessEqual((plan - self.plan).norm(dim=2).max(), 1.+1e-12)

    def test_pole_carries_across_switch(self):
        a, mat = .75, np.array([[.85, .1], [-.3, .71]])
        x = torch.cat([self.x, self.plan], 1).numpy()
        held, poses = np.zeros_like(x[:, 0]), []
        for i in range(x.shape[1]):
            held = a*held + (1.-a)*x[:, i] @ mat
            poses.append(held.copy())
        poses = np.stack(poses, 1)
        truth = np.cumsum(poses, 1) - ref.R*poses
        head = ref.Head("pole", mat-ref.I, 30)
        assert_near(ref.apply(x[:, :25], head), truth[:, 24])
        assert_near(np.einsum("bti,tij->bj", x[:, ::-1], ref.kernel(head)), truth[:, 49])
        self.assertGreater(np.max(abs(truth[:, 49]-truth[:, 24]-ref.apply(x[:, 25:], head))), .5)

    def test_counterfactuals_and_static_after_expansion(self):
        b = m.Basis("ring3", "cpu")
        h = b.ingest(self.x)
        full = m.fit(h, self.y, ref.R, b)
        short = m.fit(h, self.y, ref.R, b, short=True)
        for action in ("muted", "reset", "short", "swapped"):
            head = short if action == "short" else full
            x = self.x
            if action == "swapped":
                x = torch.cat([x[:, :5], x[:, 10:15], x[:, 5:10], x[:, 15:]], 1)
            result = m.revise(b.ingest(x), self.plan, head, b, ref.R,
                              muted=action == "muted", reset=action == "reset")
            expected = ref.inverse(self.x.numpy(), self.plan.numpy(), ref.Head(head.kind, head.weight.numpy()), action)
            assert_near(result, expected)

    def test_one_row_inversion(self):
        valid = torch.arange(len(self.x)) % 3 != 0
        h = m.Basis("static", "cpu").ingest(self.x)
        value = online.instantaneous(h, self.y, valid, self.plan)
        assert_near(value, ref.single(self.x.numpy(), self.y.numpy(), valid.numpy(), self.plan.numpy()))
        self.assertTrue(torch.equal(value[~valid], self.plan[~valid]))

    def test_silent_origin_and_malformed_inputs(self):
        b = m.Basis("static", "cpu")
        h = b.ingest(self.x)
        self.assertTrue(torch.equal(m.revise(h, self.plan, None, b, ref.R), self.plan))
        with self.assertRaises(ValueError):
            b.ingest(self.x.float())
        with self.assertRaises(ValueError):
            b.ingest(self.x[:, :-1])
        with self.assertRaises(ValueError):
            m.predict(h, None, m.Basis("pole", "cpu"), ref.R)
        self.x[0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            b.ingest(self.x)


class RolloutTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(73)
        self.x = torch.randn((25, 25, 2), generator=g, dtype=m.FLOAT)
        self.y = self.x.sum(1)-ref.R*self.x[:, -1]
        self.mask = torch.ones(25, dtype=torch.bool)
        self.state = online.MotorBank("dynamic", "cpu", controls=True)

    def batch(self, y, n=25, live=25):
        pred = self.state.begin(self.x)
        rows = torch.arange(live)
        plans, routes = self.state.issue(rows, y[rows], rows < n, self.x[rows], -self.x[rows])
        event = self.state.finish()
        return pred, plans, routes, event

    def test_order_and_empty_batch(self):
        s = self.state
        with self.assertRaises(RuntimeError):
            s.finish()
        s.begin(self.x)
        with self.assertRaises(RuntimeError):
            s.begin(self.x)
        with self.assertRaises(ValueError):
            s.issue(torch.zeros(25, dtype=torch.long), self.y, self.mask, self.x, self.x)
        with self.assertRaises(RuntimeError):
            s.finish()
        s.issue(torch.arange(25), self.y, self.mask, self.x, self.x)
        with self.assertRaises(RuntimeError):
            s.issue(torch.arange(25), self.y, self.mask, self.x, self.x)
        s.finish()
        pred, plans, routes, event = self.batch(self.y, 0, 0)
        self.assertEqual(event["support"], 0)
        self.assertEqual(len(routes["dynamic"]), 0)
        self.assertEqual(len(plans["instant"]), 0)

    def test_first_abnormality_allocates_without_history_replay(self):
        for _ in range(2):
            self.batch(self.y)
        self.assertIsNone(self.state.pending)
        pred, plans, routes, first = self.batch(-self.y)
        self.assertTrue(first["expanded"])
        self.assertEqual(first["history_bytes"], 25*32)
        self.assertEqual(first["fit"], "static")
        self.assertIsNone(self.state.pending.full)
        self.assertTrue(torch.equal(plans["dynamic"], self.x))
        saved = self.state.pending
        for n in (0, 2, 5):
            event = self.batch(self.y, n)[3]
            self.assertIs(self.state.pending, saved)
            self.assertNotIn("validation", event)
        _, second, _, ev = self.batch(-self.y)
        self.assertTrue(torch.equal(second["dynamic"], self.x))
        self.assertEqual(ev["admit"][:2], [1, "static"])
        self.assertEqual(ev["history_bytes"], 25*80)
        self.assertEqual(ev["fit"], "ring3")
        _, third, _, _ = self.batch(-self.y)
        self.assertFalse(torch.equal(third["dynamic"], self.x))

    def test_no_cross_row_or_self_validation_leak(self):
        a, b = [online.MotorBank("dynamic", "cpu", controls=True) for _ in range(2)]
        for device in (a, b):
            self.state = device
            self.batch(-self.y)
            self.batch(-self.y)
        self.state = a
        x, p, route, _ = self.batch(self.y)
        self.state = b
        y = self.y.clone()
        y[1:] *= -1
        z, q, other, _ = self.batch(y)
        self.assertTrue(torch.equal(x, z))
        for key in p:
            self.assertTrue(torch.equal(p[key][0], q[key][0]))
        self.assertFalse(torch.equal(route["dynamic"], other["dynamic"]))

    def test_promotion_of_history_requires_later_batch(self):
        history = m.Basis("ring3", "cpu").ingest(self.x)
        response = self.y + 4*history.states[:, 2]
        self.batch(response)
        _, _, _, two = self.batch(response)
        self.assertNotIn("ring3", two.get("admit", []))
        _, _, _, three = self.batch(response)
        self.assertEqual(three["admit"][1], "ring3")
        _, plans, routes, _ = self.batch(response)
        self.assertFalse(torch.equal(plans["dynamic"], plans["swapped"]))
        self.assertFalse(torch.equal(plans["dynamic"], plans["short"]))
        self.assertTrue(torch.equal(routes["active"], routes["dynamic"]))


if __name__ == "__main__":
    unittest.main()
