"""CPU tests for interaction memory, replay boundaries and the original P1 policy."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import mqr_jepa_interaction_growth as run
from mqr.jepa.action_skill import BASE, Head
from mqr.jepa.interaction_ring import GrowingMemory, HistoryRing, MemoryBranch


class InteractionRingTests(unittest.TestCase):
    def test_proper_rotations_preserve_norm_and_encode_order(self):
        ring = HistoryRing(2, width=8, seed=22).double()
        x = torch.eye(2, dtype=torch.float64)
        eye = torch.eye(8, dtype=torch.float64)
        for token in x:
            q = ring.step(token.expand(8, -1), eye)
            torch.testing.assert_close(q @ q.T, eye, rtol=0., atol=2e-15)
            self.assertAlmostEqual(torch.linalg.det(q).item(), 1., places=13)
        ab = ring(x[None])
        ba = ring(x.flip(0)[None])
        self.assertGreater((ab - ba).norm().item(), 1e-3)
        self.assertTrue(torch.equal(ring.step(torch.zeros_like(x[:1]), ab), ab))
        h = ring(x.repeat(128, 1)[None])
        self.assertAlmostEqual(h.norm().item(), ring.initial(1).norm().item(), places=12)

    def test_replay_uses_ten_probe_writes_then_one_per_completed_step(self):
        tokens = torch.randn(2, 15, 22, generator=torch.Generator().manual_seed(9))
        for mode in run.MODES:
            with self.subTest(mode=mode):
                branch = MemoryBranch(mode, 4)
                self.assertEqual(torch.count_nonzero(branch(tokens)).item(), 0)
                with torch.no_grad():
                    branch.projection.weight.copy_(torch.eye(16, branch.width))
                replay = branch(tokens)
                self.assertEqual(replay.shape, (2, 6, 16))
                h = branch.initial(2)
                for t, x in enumerate(tokens.unbind(1)):
                    h = branch.write(x, h)
                    if t >= 9:
                        torch.testing.assert_close(replay[:, t-9], branch.read(h))
                other = tokens.clone()
                other[:, 12:] *= -1.
                changed = branch(other)
                self.assertTrue(torch.equal(replay[:, :3], changed[:, :3]))
                self.assertFalse(torch.equal(replay[:, 3:], changed[:, 3:]))
                with self.assertRaises(ValueError):
                    branch(tokens[:, :9])

    def test_zero_insertion_and_equivalence_to_preallocated_weights(self):
        g = torch.Generator().manual_seed(3)
        tokens, memory = torch.randn(2, 14, 22, generator=g), torch.randn(2, 5, 16, generator=g)
        live, fixed = GrowingMemory(), GrowingMemory()
        self.assertTrue(torch.equal(live(tokens, memory), memory))
        first, prior = live.grow("ring", 6), fixed.grow("ring", 6)
        reserved = fixed.grow("ring", 7)
        with torch.no_grad():
            first.projection.weight.copy_(torch.eye(16))
            prior.load_state_dict(first.state_dict())
        before = live(tokens, memory).detach().clone()
        self.assertFalse(torch.equal(before, memory))
        extra = live.grow("ring", 7)
        self.assertTrue(torch.equal(before, live(tokens, memory)))
        self.assertTrue(torch.equal(before, fixed(tokens, memory)))
        with torch.no_grad():
            for b in (extra, reserved):
                b.projection.weight.copy_(.2 * torch.eye(16))
        after = live(tokens, memory)
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(torch.equal(before, memory + first(tokens)))
        self.assertTrue(torch.equal(after, fixed(tokens, memory)))


class InteractionRolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(73)
            model = run.p1.BidirectionalMQRJEPAWorldModel(run.p1.RouteAP1Config())
        cls.model = model.cpu().eval().requires_grad_(False)
        env = run.p1.PushCubeV4Env(run.p1.make_p1_env_config())
        cls.eps = [run.episode(env, 18101, name, 0, 0) for name in ("nominal", "aniso_lateral_skew")]
        cls.plan = ((BASE, Head("static", (-.3, .8, .1, .2))), np.array([1., -1.]))

    def test_body_intervention_fixes_pusher_and_geometry(self):
        env = run.p1.PushCubeV4Env(run.p1.make_p1_env_config())
        ref = self.eps[0]
        for name in ("light", "heavy"):
            ep = run.episode(env, 18101, name, 0, 0)
            self.assertEqual(run.f.start_id(ep), run.f.start_id(ref))
            np.testing.assert_array_equal(ep.hist_actions, ref.hist_actions)
            changed = {k for k, v in ep.env_params.items() if v != ref.env_params[k]}
            self.assertEqual(changed, {"cube_mass", "floor_friction"})
        other = run.episode(env, 18101, "nominal", 0, 1)
        self.assertNotEqual(run.f.start_id(other), run.f.start_id(ref))

    def test_disabled_and_zero_growth_match_skills04(self):
        heads, sign = self.plan
        ref = run.c.a.execute(self.model, self.eps, list(heads), lateral_sign=sign)
        for branches in ((), (MemoryBranch("ring", 3),)):
            result = run.rollout(self.model, self.eps, self.plan, branches)
            for key in ("steps", "commands", "success", "wall"):
                np.testing.assert_array_equal(result[key], ref["collision" if key == "wall" else key])

    def test_logged_tokens_reproduce_live_mpc_memory(self):
        branch = MemoryBranch("ring", 41)
        with torch.no_grad():
            branch.projection.weight.copy_(torch.eye(16))
        used = []
        evaluate = run.p1.CandidateMPCController.evaluate_candidates

        def record(controller, z, memory, *args, **kwargs):
            used.append(memory.clone())
            return evaluate(controller, z, memory, *args, **kwargs)

        with patch.object(run.p1.CandidateMPCController, "evaluate_candidates", record):
            row = run.rollout(self.model, self.eps, self.plan, (branch,))
        tokens = row["tokens"]
        probe = np.stack([e.obs_seq[:11] for e in self.eps])
        commands = np.stack([e.hist_actions[:10] for e in self.eps])
        commands[:, :, 1] *= self.plan[1][:, None]
        errors = run.c.a.innovations(self.model, probe, commands)
        np.testing.assert_array_equal(tokens[:, :10, :16], errors)
        np.testing.assert_array_equal(tokens[:, :10, 16:18], commands)
        np.testing.assert_array_equal(tokens[:, :10, 18:], probe[:, 1:, [2, 3, 6, 7]])
        torch.testing.assert_close(tokens[:, 10:, 16:18], row["action"][:, :-1])
        torch.testing.assert_close(torch.stack(used, 1), row["memory"] + branch(tokens))

    @staticmethod
    def replay():
        # Synthetic unequal episode lengths include 1, 3 and 5 step boundary cases.
        g = torch.Generator().manual_seed(90)
        def draw(t, width):
            return torch.randn(4, t, width, generator=g)
        return dict(steps=torch.tensor([1, 3, 5, 7]), success=torch.tensor([1, 0, 0, 1], dtype=torch.bool),
                    tokens=draw(16, 22), memory=draw(7, 16), action=draw(7, 2).tanh(),
                    nominal=draw(7, 2).tanh(), z=draw(8, 16), goal=draw(1, 16)[:, 0])

    def test_each_frozen_head_backpropagates_to_the_added_branch(self):
        row = self.replay()
        branch = MemoryBranch("ring", 3)
        for active in (False, True):
            if active:
                with torch.no_grad():
                    branch.projection.weight.copy_(torch.eye(16))
            memory = row["memory"] + branch(row["tokens"])
            scores, _ = run.losses(self.model, row, memory, run.valid_origins(row))
            for key in ("mse1", "mse3", "mse5", "brier", "actor"):
                with self.subTest(active=active, loss=key):
                    proj, cell = torch.autograd.grad(scores[key], (branch.projection.weight, branch.cell.weight),
                                                     retain_graph=True)
                    self.assertTrue(torch.isfinite(proj).all() and torch.isfinite(cell).all())
                    self.assertGreater(proj.norm().item(), 0.)
                    self.assertEqual(cell.norm().item() > 0., active)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_replay_matches_only_complete_continuations(self):
        row = self.replay()
        ids = run.valid_origins(row)
        origins = [(i, t) for i, n in enumerate(row["steps"]) for t in range(int(n))]
        self.assertEqual(list(zip(*[x.tolist() for x in ids])), origins)
        scores, _ = run.losses(self.model, row, row["memory"], ids)
        for horizon in (1, 3, 5):
            errors = []
            for i, t in origins:
                if t + horizon <= row["steps"][i]:
                    z = row["z"][i:i+1, t]
                    for k in range(t, t+horizon):
                        z = self.model.predict_next(z, row["memory"][i:i+1, t], row["action"][i:i+1, k])
                    errors.append((z - row["z"][i, t+horizon]).square().mean())
            torch.testing.assert_close(scores[f"mse{horizon}"], torch.stack(errors).mean())
        for i, n in enumerate(row["steps"]):
            for key in ("memory", "action", "nominal"):
                row[key][i, n:] = 100.
            row["z"][i, n+1:] = 100.
        padded, _ = run.losses(self.model, row, row["memory"], ids)
        for key in scores:
            self.assertTrue(torch.equal(scores[key], padded[key]))


if __name__ == "__main__":
    unittest.main()
