"""Causality, orthogonal projection and independent replay for the actuator memory."""
import copy
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_lattice_reference as reference
from analysis import mqr_jepa_motor_lattice as audit
from experiments import mqr_jepa_motor_lattice as run
from mqr.jepa import motor_lattice as ml
from test_mqr_jepa_motor_stream import fake


def commands() -> torch.Tensor:
    return torch.randn((25, 25, 2), dtype=torch.float64, generator=torch.Generator().manual_seed(241))


class LatticeTest(unittest.TestCase):
    def test_open_ports_and_impulse_projection(self):
        x = commands()
        for a in (0., 2.**-.5, .95):
            h, v = ml.twist(x[0], x[1], a)
            torch.testing.assert_close(h.square()+v.square(), x[0].square()+x[1].square(),
                                       rtol=1.e-14, atol=1.e-14)
        b = ml.Filter("lattice", "cpu")
        for p in (.0, .9, .275):
            self.assertTrue(b.grow(p))
            y = b.estimate(b.stream(x), len(b.poles)).numpy()
            response, missing = reference.projection("lattice", b.poles)
            np.testing.assert_allclose(y, np.einsum("ak,bkd->abd", response[:, ::-1], x.numpy()),
                                       rtol=1.e-12, atol=1.e-12)
            np.testing.assert_allclose([ml.remainder(b.poles, a) for a in ml.GRID], missing, atol=1.e-14)
        self.assertFalse(b.grow(.95))

    def test_cache_and_coordinate_equivalence(self):
        x = commands()
        for left, right, width in (("lattice", "parallel", 3), ("exact", "history", 0)):
            a, b = ml.Filter(left, "cpu"), ml.Filter(right, "cpu")
            for p in (.0, .9, .275)[:width]:
                self.assertTrue(a.grow(p))
                self.assertTrue(b.grow(p))
            u = a.estimate(a.stream(x), len(a.poles))
            v = b.estimate(b.stream(x), len(b.poles))
            torch.testing.assert_close(u, v, rtol=1.e-11, atol=1.e-11)
        self.assertEqual(b.stream(x).nbytes, 25*26*16)

    def test_fixed_old_heads_never_gain_history(self):
        b, x = ml.Filter("lattice", "cpu"), commands()
        self.assertTrue(b.grow(.8))
        self.assertFalse(b.grow(.7))
        old = b.stream(x)
        head = ml.Model(24, 1, torch.eye(2, dtype=ml.FLOAT))
        self.assertTrue(b.grow(.95))
        current = b.stream(x)
        self.assertTrue(torch.equal(old.ports, current.ports[:, :1]))
        self.assertTrue(torch.equal(b.predict(old, head), b.predict(current, head)))
        self.assertTrue(torch.equal(b.solve(old, head, x), b.solve(current, head, x)))
        self.assertFalse(torch.equal(b.solve(old, head, x), b.solve(current, head, x, "drop_level")))

    def test_last_command_retains_full_search(self):
        x = commands()
        b = ml.Filter("last_grid", "cpu")
        state = b.stream(x)
        goal = state.total-(.8+.2*ml.BOUNDARY)*state.last
        best = b.fit(state, goal)
        self.assertEqual((best.index, best.depth), (32, 0))
        self.assertEqual(ml.Filter("static", "cpu").fit(state, goal).index, 0)
        self.assertEqual(state.nbytes, 25*32)

    def test_adaptation_never_changes_committed_batch(self):
        bank = ml.ResponseBank("lattice", "cpu", interventions=True)
        x = commands()
        valid = torch.ones(25, dtype=torch.bool)
        rows = torch.arange(25)
        with self.assertRaises(RuntimeError):
            bank.finish()
        prediction = bank.begin(x)
        with self.assertRaises(RuntimeError):
            bank.begin(x)
        observed = prediction*.45
        plans, _ = bank.issue(rows, observed, valid, x)
        self.assertFalse(bank.pending or bank.stable or bank.basis.poles)
        self.assertTrue(torch.equal(plans["lattice"], x))
        first = bank.finish()
        self.assertIn("appended", first)
        self.assertEqual(first["fit"][1], 0)
        bank.begin(x)
        with self.assertRaises(ValueError):
            bank.issue(rows*0, observed, valid, x)
        plans, _ = bank.issue(rows, observed, valid, x)
        self.assertTrue(torch.equal(plans["lattice"], plans["last"]))
        second = bank.finish()
        self.assertEqual(second["fit"][1], 1)
        self.assertIn("admit", second)
        self.assertEqual(bank.stable[second["admit"]].depth, 0)

    def test_no_reveal_between_peers(self):
        data = fake(908, 100, .8)
        changed = copy.deepcopy(data)
        changed["delta"][26] += 100.
        first = run.submit(run.policies("cpu"), data, .73, "cpu")[0]
        other = run.submit(run.policies("cpu"), changed, .73, "cpu")[0]
        keep = np.arange(50) != 26
        for k, values in first.items():
            same = slice(0, 50) if k.startswith("pred_") else np.flatnonzero(keep)
            np.testing.assert_array_equal(values[same], other[k][same])

    def test_replay_and_tampering(self):
        agents, replay = run.policies("cpu"), audit.banks()
        for i, a in enumerate((0., .35, .82, .35, 0., .82)):
            data = fake(202+i, 78, a)
            plans, events = run.submit(agents, data, .73, "cpu")
            maxima = audit.rebuild(replay, data, .73, plans, events)
            self.assertLess(max(maxima.values()), 1.e-6)
            self.assertTrue(np.array_equal(plans["history"], plans["exact"]))
            if not i:
                self.assertFalse(agents["lattice"].basis.poles)
                plans["route_lattice"][0] += 1
                with self.assertRaises(ValueError):
                    audit.rebuild(audit.banks(), data, .73, plans, events)
        data = fake(212, 0, .2)
        plans, events = run.submit(agents, data, .73, "cpu")
        audit.rebuild(replay, data, .73, plans, events)
        self.assertTrue(all(e["next"] == e["active"] and "fit" not in e for e in events["lattice"]))


if __name__ == "__main__":
    unittest.main()
