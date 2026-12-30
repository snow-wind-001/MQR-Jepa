"""Independent reference checks for the PushT progress and gain development study."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_intact_temporal as audit
from experiments import mqr_jepa_intact_temporal as run
from mqr.jepa import intact_temporal as op
from mqr.jepa.intact_ring import PathMemory, PlaneUpdate
import test_mqr_jepa_intact_ring as fixture


class TemporalMath(unittest.TestCase):
    def test_axial_map_inverse_order_and_singular_values(self):
        torch.manual_seed(120)
        q = torch.linalg.qr(torch.randn(12, 8, 2, dtype=torch.float64))[0]
        g = torch.linspace(.5**.5, 2.**.5, 12, dtype=q.dtype)[:, None]
        angle = torch.linspace(0., .525, 12, dtype=q.dtype)[:, None]
        plane = PlaneUpdate(q[..., 0], q[..., 1], angle, q[..., 0])
        for simple in (True, False):
            transform = op.AxialMap(plane, g, simple)
            x = torch.randn_like(q[..., 0])
            prediction = transform.rotate(x)
            torch.testing.assert_close(transform.rotate(prediction, inverse=True), x, atol=2.e-14, rtol=0)
            basis = torch.eye(8, dtype=q.dtype)
            full = torch.stack([transform.rotate(col.expand_as(x)) for col in basis], -1)
            sv = torch.linalg.svdvals(full)
            expected = torch.cat((torch.ones_like(sv[:, :-1]), g), dim=1).sort(descending=True).values
            torch.testing.assert_close(sv, expected, atol=2.e-14, rtol=0)

    def test_no_amplitude_for_zero_excitation_error_or_inactive_gate(self):
        d = torch.tensor([[0.], [1.], [1.], [1.], [1.]])
        error = torch.tensor([[1.], [0.], [1.], [10.], [-1.]])
        enable = torch.tensor([[True], [True], [False], [True], [True]])
        scale = op.AxialMap.gain(d, error, enable)
        torch.testing.assert_close(scale[:, 0], torch.tensor([1., 1., 1., 2.**.5, .5**.5]))
        with self.assertRaises(ValueError):
            op.AxialMap.gain(d, error, enable.squeeze(-1))

    def test_early_and_recent_use_identical_per_write_normalization(self):
        generator = torch.Generator().manual_seed(35)
        data = torch.randn((5, 4, 8), generator=generator, dtype=torch.float64)
        initial = torch.randn((4, 8), generator=generator, dtype=data.dtype)
        goal = torch.zeros_like(initial)
        def write(x, recent):
            h = op.WeightedPath(**vars(PathMemory.start(initial, goal, 5)), recent=recent)
            for i, d in enumerate(x):
                h.write_block(d, "path_sum", i, 5)
            self.assertFalse(h.pending.any())
            self.assertEqual(h.select(torch.tensor([3, 1])).recent, recent)
            return h.h
        a = write(data, True)
        b = write(data.flip(0), False)
        torch.testing.assert_close(a, b, rtol=0., atol=3.e-15)
        self.assertGreater(float((a-write(data, False)).norm()), 1.)

    def test_sources_and_normalizer_disjoint(self):
        lengths = np.full(3400, 90, dtype=np.int64)
        prev = dict(test=list(range(400)), val=list(range(400, 700)), train=list(range(700, 3400)))
        extra = set(range(3200, 3400))
        splits = run.masks(lengths, prev, extra)
        held, used = set(range(700)) | extra, set()
        original = run.progress.fresh_pools(lengths, prev)
        held.update(e for x in original.values() for e in x["test"])
        for split in splits.values():
            train = set(split["train"])
            fresh = set(split["test"])
            self.assertFalse(fresh & (train | held | used))
            self.assertFalse(train & held)
            used |= fresh
        self.assertEqual(len(used), 600)
        self.assertFalse(used & train)
        self.assertEqual(len({tuple(s["train"]) for s in splits.values()}), 1)

    def test_full_development_uses_one_device_initialization(self):
        commands = []
        saved = run.e1.run_cell
        with patch.object(sys, "argv", ["test"]), patch.object(run.e1, "main", lambda: commands.append(sys.argv[:])):
            run.main()
        self.assertEqual(len(commands), 1)
        cmd = commands[0]
        self.assertEqual(cmd[cmd.index("--train-seeds")+1:cmd.index("--eval-seeds")], ["0", "42", "3072"])
        self.assertEqual(cmd[cmd.index("--eval-seeds")+1:cmd.index("--n-dev")], list(map(str, run.DRAWS)))
        self.assertIs(run.e1.run_cell, saved)

    def test_resume_does_not_regenerate_covered_rows(self):
        with TemporaryDirectory() as f, patch.object(run.e1, "run_cell") as upstream, run.registered(True):
            folder = Path(f)
            manifest = folder/"manifest.json"
            run.e1.write_json(manifest, {})
            args = Namespace(out=folder, n_dev=12, split="dev", actuator="nominal")
            par = (None, args, "pusht", 3072, 32171, "direct", "test", manifest, {}, "uuid")
            run.e1.run_cell(*par)
            upstream.assert_called_once()
            path = folder/"dev-pusht-s3072-e32171-direct.json"
            row = dict(task="pusht", mode="direct", train_seed=3072, eval_seed=32171, n_eval=12,
                       manifest_sha256=run.e1.sha256_file(manifest),
                       script_sha256=run.e1.sha256_file(Path(run.e1.__file__)))
            run.e1.write_json(path, row)
            with patch.object(run.reset, "validate"):
                self.assertEqual(run.e1.run_cell(*par), row)
                upstream.assert_called_once()
                run.e1.write_json(manifest, dict(changed=True))
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    run.e1.run_cell(*par)
            args.split = "official"
            with self.assertRaisesRegex(ValueError, "development"):
                run.e1.run_cell(*par)


class Plans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.DirectContractTests.setUpClass()
        cls.base = fixture.DirectContractTests.direct
        cls.subject = type("Temporal", (op.TemporalMixin, cls.base), {})

    def test_every_mode_against_independent_dense_inverse_and_gate(self):
        torch.manual_seed(569)
        model = self.subject(encoder=fixture._Encoder(), predictor=fixture._Predictor(),
                             action_encoder=nn.Identity(), intent_actor=fixture._Actor()).eval()
        direct = self.base(encoder=fixture._Encoder(), predictor=fixture._Predictor(),
                           action_encoder=nn.Identity(), intent_actor=fixture._Actor()).eval()
        first = {k: torch.randn(5, 1, 8) for k in ("pixels", "goal", "action")}
        first["_ring_slot"] = torch.arange(5)
        plan = direct.get_action(first, 5)
        idx = torch.tensor([3, 1, 4])
        follow = {k: x[idx].clone() for k, x in first.items()}
        follow["pixels"][0] += 3.5
        follow["pixels"][1] -= 1.8
        follow["pixels"][2] = follow["goal"][2]
        follow["action"] = plan[idx, -1:]
        baseline = direct.get_action(follow, 5)
        for mode in op.MODES:
            with self.subTest(mode=mode):
                model.reset_ring(op.TemporalConfig(mode, .5, .75, {}))
                steps = []
                def save(_, args, result):
                    steps.append(result.shape)
                original = model.rollout_one_step
                predicted = []
                def observe(*args, **kwargs):
                    val = original(*args, **kwargs)
                    predicted.append(val[0][:, -1].numpy())
                    return val
                with model.predictor.register_forward_hook(save):
                    with patch.object(model, "rollout_one_step", side_effect=observe):
                        self.assertTrue(torch.equal(model.get_action(first, 5), plan))
                    action = model.get_action(dict(follow, state=torch.full((3, 99), float("nan"))), 5)
                self.assertEqual(len(steps), 10)
                self.assertTrue(torch.equal(action[2:], baseline[2:]))
                log = model.ring_log[-1]
                self.assertEqual(log["admitted"], [True, True, False])
                y = np.stack([first["pixels"][:, 0].numpy(), first["goal"][:, 0].numpy(), *predicted], 1)
                for j, i in enumerate(idx):
                    x = np.array(log["rotation_trace"])[:, :, j]
                    now = np.vstack([follow["pixels"][j, 0].numpy(), y[i, 1], x[:, 3]])
                    result = audit.replay(y[i].astype(float), now, x, mode)
                    self.assertAlmostEqual(result["angle"], log["rotation_angle"][j], places=5)
                    self.assertAlmostEqual(result["scale"], log.get("axial_scale", [1.]*3)[j], places=5)
                    x[1, 1, 0] += .1
                    with self.assertRaisesRegex(ValueError, "Incorrect"):
                        audit.replay(y[i].astype(float), now, x, mode)


if __name__ == "__main__":
    unittest.main()
