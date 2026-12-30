"""Check Direct integration and independent physical branch semantics without a dataset."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments import mqr_jepa_predictor_control as run
from mqr.jepa.intact_predictor import direct_plan
from mqr.jepa.predictor_fusion import PredictorFusion
from test_mqr_jepa_predictor_fusion import ToyModel


class DirectToy(ToyModel):
    def rollout_one_step(self, history, u, actions, size):
        a = actions.clone()
        a[:, -1] = u
        p = self.predict(history[:, -size:], a[:, -size:].contiguous())[:, -1:]
        return torch.cat((history, p), 1), torch.cat((a, u[:, None]), 1)

    def get_action(self, info, horizon=5):
        current, goal = (self.projector(info[k].flatten(1)) for k in ("pixels", "goal"))
        states = current[:, None]
        history = info["action"]
        chosen = []
        for i in range(horizon):
            x = states[:, -1]
            # A dense 1-token view avoids an unrelated CPU BLAS stride rounding.
            prior = self.action_encoder(history[:, -1:].contiguous())[:, -1]
            u = self.intent_actor.action_mean(x, self.goal_intent(x, goal, horizon-i), prior)
            chosen.append(u)
            states, history = self.rollout_one_step(states, u, history, 3)
        return torch.stack(chosen, 1)


class TestIntegration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(70312)
        self.model = DirectToy().double().eval().requires_grad_(False)
        self.info = {k: torch.randn(6, 1, 3, 2, 2, dtype=torch.double) for k in ("pixels", "goal")}
        self.info["action"] = torch.randn(6, 1, 4, dtype=torch.double)

    def adapter(self, name="ring", project=False):
        net = PredictorFusion(name, projection=project, width=12, action_dim=4, dim=8, rank=3).double()
        for p in net.parameters():
            nn.init.normal_(p, std=.15)
        return net.eval().requires_grad_(False)

    def test_matches_independent_recurrence(self):
        for mode in ("ring", "last", "gru", "sum", "linear", "commuting", "shrink", "frozen"):
            net = self.adapter(mode, mode not in ("shrink", "frozen"))
            for method in ("keep", "off", "swap", "current", "reset"):
                data = direct_plan(self.model, net, self.info, method=method)
                a, g = (net.project(self.model, self.info[k].flatten(2))[:, 0] for k in ("pixels", "goal"))
                expected = net.plan(self.model, a, g, self.info["action"][:, 0], method=method)
                self.assertTrue(torch.equal(data.actions, expected.actions))
                self.assertTrue(torch.equal(data.prediction, expected.prediction))

    def test_off_restores_both_increment_paths(self):
        net = self.adapter(project=True)
        original = self.model.get_action(self.info)
        off = direct_plan(self.model, net, self.info, projector=False, method="off")
        pred = direct_plan(self.model, net, self.info, projector=False)
        proj = direct_plan(self.model, net, self.info, method="off")
        self.assertTrue(torch.equal(original, off.actions))
        self.assertTrue(torch.equal(original[:, 0], pred.actions[:, 0]))
        self.assertFalse(torch.equal(original[:, 1], pred.actions[:, 1]))
        self.assertFalse(torch.equal(original[:, 0], proj.actions[:, 0]))

    def test_swap_respects_clock_and_isolation(self):
        net = self.adapter()
        base = direct_plan(self.model, net, self.info)
        exchange = direct_plan(self.model, net, self.info, method="swap")
        _ = direct_plan(self.model, net, {k: v[:1] for k, v in self.info.items()})
        later = direct_plan(self.model, net, self.info)
        self.assertTrue(torch.equal(later.actions, base.actions))
        self.assertTrue(torch.equal(exchange.actions[:, :3], base.actions[:, :3]))
        self.assertFalse(torch.equal(exchange.actions[:, 3], base.actions[:, 3]))

    def test_hook_cleanup_on_interrupted_call(self):
        original = self.model.get_action(self.info)
        with patch.object(self.model.predictor, "forward", side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                direct_plan(self.model, self.adapter(), self.info)
        self.assertFalse(self.model.predictor._forward_hooks)
        self.assertFalse(self.model.projector._forward_hooks)
        self.assertTrue(torch.equal(self.model.get_action(self.info), original))

    def test_forbids_private_and_extra_history(self):
        for info in (dict(self.info, reward=1.), dict(self.info, action=self.info["action"].repeat(1, 2, 1)),
                     dict(self.info, pixels=self.info["pixels"][:, 0])):
            with self.assertRaises(ValueError):
                direct_plan(self.model, self.adapter(), info)


class Serial:
    def map(self, func, tasks, chunksize=1):
        return map(func, tasks)


class TestPhysical(unittest.TestCase):
    def setUp(self):
        self.a = np.ones((4, 25, 2), dtype=np.float32)
        self.b = 2*self.a[:2]
        self.stops = np.array([13, 26, 25, 50])
        self.slots = np.array([1, 3])

    def test_unissued_proposals_are_excluded(self):
        out = run.issue(self.a, self.b, self.slots, self.stops)
        self.assertEqual(out.shape, (4, 50, 2))
        self.assertTrue(np.array_equal(out.sum((1, 2)), [26., 54., 50., 150.]))
        for row, n in zip(out, self.stops):
            self.assertTrue((row[n:] == 0.).all())

    def test_no_cross_slot_or_post_stop_mapping(self):
        for slots in (self.slots[::-1], np.array([1, 1]), np.array([2, 3]), np.array([1., 3.])):
            with self.assertRaises(ValueError):
                run.issue(self.a, self.b, slots, self.stops)
        for n in (0, 51):
            wrong = self.stops.copy()
            wrong[-1] = n
            with self.assertRaises(ValueError):
                run.issue(self.a, self.b, self.slots, wrong)

    def test_new_pixels_and_actual_preceding_action(self):
        observed = []
        start = np.arange(4)
        source = (start, start+5, [None]*4, np.zeros((4, 5, 2), dtype=np.float32))

        def solve(x, goals, preceding):
            observed.append((x, goals, preceding))
            raw = np.arange(len(x)*50, dtype=np.float32).reshape(len(x), 5, 10)
            return {}, raw

        def physics(item):
            _, seed, u = item
            n = self.stops[seed-500]
            boundary = len(u) == 25 and n > 25
            return min(n, len(u)), n <= len(u), np.zeros((len(u)+2, 10)), seed if boundary else None

        with patch.object(run, "simulate", physics):
            _, fields = run.fork(solve, source, 500, np.array([[.1, -.2], [.45, 1.1]]), Serial())
        self.assertEqual(len(observed), 2)
        actual, goals, history = observed[1]
        self.assertTrue(np.array_equal(actual, [501, 503]))
        self.assertTrue(np.array_equal(goals, [6, 8]))
        self.assertTrue(np.array_equal(history, fields["sent"][self.slots, 20:25]))
        self.assertTrue(np.array_equal(fields["stops"], self.stops))

    def test_all_terminal_at_boundary(self):
        def solver(*args):
            return {}, np.zeros((4, 5, 10), dtype=np.float32)

        with patch.object(run, "simulate", return_value=(25, True, np.zeros((27, 10)), None)):
            meta, fields = run.fork(solver, (None, None, [None]*4, None), 300, np.eye(2), Serial())
        self.assertEqual(len(meta["calls"]), 1)
        self.assertEqual(fields["second"].shape, (0, 5, 10))
        self.assertTrue((fields["stops"] == 25).all())

    def test_requires_all_planned_comparators(self):
        self.assertEqual(len(set(run.ARMS)), 23)
        self.assertTrue(all(run.forecast.VARIANTS[k].stimulation == "actual" for k in run.ARMS))
        self.assertEqual(run.PRIMARY, "multi_ring")

    def test_replan_checks_equal_inputs_only(self):
        receipt = dict(calls=[{}, dict(inputs={"pixels": "a"})])
        records = {k: dict(receipt=receipt) for k in ("frozen", run.PRIMARY)}
        base = dict(slots=self.slots, second=np.zeros((2, 5, 10)))
        changed = dict(slots=self.slots, second=base["second"].copy())
        changed["second"][:, 2:] = 1.
        with self.assertRaisesRegex(ValueError, "second prefix"):
            run.replan_check("multi_ring_swap", receipt, changed, records, base, base)
        other = dict(calls=[{}, dict(inputs={"pixels": "b"})])
        run.replan_check("multi_ring_swap", other, changed, records, base, base)
        changed["second"][:, :3] = 0.
        run.replan_check("multi_ring_swap", receipt, changed, records, base, base)


if __name__ == "__main__":
    unittest.main()
