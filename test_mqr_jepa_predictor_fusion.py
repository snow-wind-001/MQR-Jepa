"""Check causality, training isolation and closed-loop use of a predictor's memory."""
import unittest

import torch
from torch import nn

from mqr.jepa import predictor_fusion as pf


class ToyAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, 3, 12))

    def forward(self, z, a):
        assert z.shape == a.shape and z.shape[1] <= 3
        return torch.tanh(z+a+self.pos_embedding[:, :z.shape[1]]).cumsum(1)/3.


class ToyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.law = nn.Linear(36, 4)

    def action_mean(self, z, intent, previous):
        return self.law(torch.cat((z, intent, previous), -1))


class ToyModel(nn.Module):
    intent_mode = "goal_displacement"
    predict_residual = False

    def __init__(self):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(12, 12), nn.BatchNorm1d(12))
        self.action_encoder = nn.Linear(4, 12)
        self.predictor = ToyAR()
        self.pred_proj = nn.Sequential(nn.Linear(12, 12), nn.BatchNorm1d(12))
        self.intent_actor = ToyActor()

    def goal_intent(self, z, goal, remaining):
        return goal-z

    def predict(self, z, u):
        h = self.predictor(z, self.action_encoder(u))
        p = self.pred_proj(h.flatten(0, 1)).reshape_as(z)
        return z+p if self.predict_residual else p


class TestPredictorFusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5731)
        self.model = ToyModel().double().eval().requires_grad_(False)
        self.z = torch.randn(5, 8, 12, dtype=torch.double)
        self.a = torch.randn(5, 8, 4, dtype=torch.double)

    def adapter(self, mode="ring", projection=False, zero=False):
        mod = pf.PredictorFusion(mode, width=12, action_dim=4, dim=8, rank=3, projection=projection).double()
        if not zero:
            for v in mod.parameters():
                nn.init.normal_(v, std=.2)
        return mod

    def plan(self, net, method="keep"):
        return net.plan(self.model, self.z[:, 0], self.z[:, 5], self.a[:, 0], method=method)

    def test_reference_rolling_and_zero_are_identical(self):
        for residual in (False, True):
            self.model.predict_residual = residual
            out = self.z[:, :1]
            expected = []
            for j in range(7):
                lo = max(0, j-2)
                p = self.model.predict(out[:, lo:], self.a[:, lo:j+1].contiguous())[:, -1:]
                out = torch.cat((out, p), 1)
                expected.append(self.model.predict(self.z[:, lo:j+1], self.a[:, lo:j+1])[:, -1:])
            for mode in (*pf.MEMORIES, "linear", "frozen"):
                net = self.adapter(mode, zero=True)
                self.assertTrue(torch.equal(net.imagine(self.model, self.z[:, 0], self.a[:, :7]), out[:, 1:]))
                torch.testing.assert_close(net.adjacent(self.model, self.z, self.a), torch.cat(expected, 1),
                                           rtol=1e-13, atol=1e-13)

    def test_shared_actor_uses_corrected_prediction(self):
        before = self.plan(self.adapter("frozen"))
        for mode in (*pf.MEMORIES, "linear", "shrink"):
            net = self.adapter(mode)
            after, off = self.plan(net), self.plan(net, "off")
            self.assertTrue(torch.equal(before.actions, off.actions))
            self.assertTrue(torch.equal(before.prediction, off.prediction))
            self.assertTrue(torch.equal(before.actions[:, 0], after.actions[:, 0]))
            self.assertFalse(torch.equal(before.actions[:, 1], after.actions[:, 1]))
            replay = net.imagine(self.model, self.z[:, 0], after.actions)
            self.assertTrue(torch.equal(replay, after.prediction))
            y = after.prediction[:, 0]
            a = self.model.action_encoder(after.actions[:, :1].contiguous())[:, -1]
            self.assertTrue(torch.equal(after.actions[:, 1],
                                        self.model.intent_actor.action_mean(y, self.z[:, 5]-y, a)))

    def test_no_read_of_future_frame_command_or_other_observations(self):
        for mode in pf.HEADS:
            net = self.adapter(mode)
            z, a = self.z.clone(), self.a.clone()
            original = net.adjacent(self.model, z, a)
            prior = net.imagine(self.model, z[:, 0], a[:, :-1])
            z[:, 4:], a[:, 4:] = 12., -773.
            z[1:], a[1:] = 311., -311.
            self.assertTrue(torch.equal(net.adjacent(self.model, z, a)[0, :4], original[0, :4]))
            self.assertTrue(torch.equal(net.imagine(self.model, z[:, 0], a[:, :-1])[0, :4], prior[0, :4]))

    def test_swap_is_causal_and_requires_noncommuting_writes(self):
        for mode in ("ring", "commuting", "sum"):
            net = self.adapter(mode)
            y = net.adjacent(self.model, self.z, self.a)
            s = net.adjacent(self.model, self.z, self.a, "swap")
            self.assertTrue(torch.equal(y[:, :2], s[:, :2]))
            if mode == "ring":
                self.assertGreater((y[:, 2]-s[:, 2]).norm().item(), .01)
                left, right = self.plan(net), self.plan(net, "swap")
                self.assertTrue(torch.equal(left.actions[:, :3], right.actions[:, :3]))
                self.assertFalse(torch.equal(left.actions[:, 3], right.actions[:, 3]))
            else:
                torch.testing.assert_close(y, s, atol=1e-13, rtol=1e-13)

    def test_lossless_rotation_long_sequence(self):
        for mode in ("ring", "commuting"):
            head = self.adapter(mode).head
            initial = head.start(5)
            state = initial
            for j in range(128):
                _, state = head.step(self.z[:, j % 8], self.a[:, j % 8], state)
            torch.testing.assert_close(state.h.norm(dim=1), initial.h.norm(dim=1), atol=1.e-13, rtol=0.)

    def test_reset_has_no_state_credit(self):
        net = self.adapter("ring")
        last = self.adapter("last")
        last.load_state_dict(net.state_dict())
        self.assertTrue(torch.equal(self.plan(net, "reset").actions, self.plan(last).actions))
        self.assertFalse(torch.equal(self.plan(net, "reset").actions, self.plan(net).actions))

    def test_plan_state_is_never_reused(self):
        net = self.adapter()
        first = self.plan(net)
        net.plan(self.model, self.z[:2, 1], self.z[:2, 3], self.a[:2, 1], horizon=3)
        self.assertTrue(torch.equal(first.actions, self.plan(net).actions))
        with self.assertRaises(ValueError):
            net.advance(self.model, self.z[:, :2], self.a[:, :2], net.initial_state(5))

    def test_training_targets_have_projection_gradients_but_bn_is_frozen(self):
        net = self.adapter(projection=True, zero=True)
        buffers = {k: v.clone() for k, v in self.model.state_dict().items()}
        z = net.project(self.model, self.z)
        self.assertTrue(torch.equal(z, net.project(self.model, self.z, False)))
        y = net.adjacent(self.model, z, self.a)
        loss = (y-z[:, 1:]).square().mean()
        loss.backward()
        self.assertGreater(net.head.feedback.weight.grad.norm().item(), 0.)
        self.assertGreater(net.projection.up.weight.grad.norm().item(), 0.)
        self.assertEqual(net.head.encoder.weight.grad.norm().item(), 0.)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(torch.equal(buffers[k], v) for k, v in self.model.state_dict().items()))
        with self.assertRaises(ValueError):
            net.project(self.model.train(), self.z)
        with self.assertRaises(ValueError):
            net.adjacent(self.model, self.z, self.a)

    def test_late_forecast_and_actor_gradient_reaches_write_gate(self):
        for mode in pf.MEMORIES:
            net = self.adapter(mode)
            y = net.imagine(self.model, self.z[:, 0], self.a[:, :-1])
            losses = pf.rollout_losses(self.model, self.z, self.a, y)
            losses["actor"].backward()
            self.assertGreater(net.head.encoder.weight.grad.norm().item(), 0.)
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_seventh_target_and_unused_final_action(self):
        net = self.adapter()
        z, a = self.z.clone(), self.a.clone()
        original = net.adjacent(self.model, z, a)
        z[:, -1], a[:, -1] = -135., 724.
        self.assertTrue(torch.equal(original, net.adjacent(self.model, z, a)))
        with self.assertRaises(ValueError):
            net.imagine(self.model, z, a)
        with self.assertRaises(ValueError):
            net.adjacent(self.model, z, a[:, :-1])

    def test_training_parameter_budget(self):
        counts = {m: sum(p.numel() for p in pf.PredictorFusion(m).parameters())
                  for m in (*pf.MEMORIES, "linear")}
        self.assertEqual(counts["ring"], 11060)
        self.assertEqual(counts["gru"], 11067)
        self.assertLess(max(counts.values())/min(counts.values()), 1.01)


if __name__ == "__main__":
    unittest.main()
