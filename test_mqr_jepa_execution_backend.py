"""Numerical backend checks independent of any camera stream or accelerator."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_execution_backend as control


class BackendReplayTest(unittest.TestCase):
    def test_same_bits_after_widening(self):
        x = np.linspace(0., 1., 13, dtype=np.float32)
        control.aligned(x, x.astype(float))
        with self.assertRaises(ValueError):
            control.aligned(x, x.astype(float)+1.e-14)
        with self.assertRaises(ValueError):
            control.aligned(x, x.copy())

    def test_setting_restored_on_failure(self):
        old = torch.backends.cudnn.allow_tf32
        with self.assertRaises(RuntimeError):
            with control.setting(not old):
                self.assertNotEqual(torch.backends.cudnn.allow_tf32, old)
                raise RuntimeError("test")
        self.assertEqual(torch.backends.cudnn.allow_tf32, old)

    def test_replay_interactions(self):
        self.compare(False)
        with self.assertRaises(ValueError):
            self.compare(True)

    def compare(self, break_link):
        opts = []
        def predict(size):
            selected = torch.backends.cudnn.allow_tf32
            opts.append(selected)
            return torch.full((size, 5, 192), float(selected), dtype=torch.float32)
        def execute(size):
            result = predict(size).double()
            return result + (1.e-14 if break_link and opts[-1] else 0.)
        def grid(*args):
            result = dict(chunk_sizes=dict(archive=[4, 2], stream=[3, 3]))
            for key, sizes in result["chunk_sizes"].items():
                data = []
                for n in sizes:
                    old = control.split.archive.forecast(n)["context"].numpy()
                    new = control.split.run.channel.imagine(n).numpy()
                    data.append((old, new))
                result["call_"+key] = control.split.variation(*(np.concatenate(x) for x in zip(*data)))
            return result
        with patch.object(control.split.archive, "forecast", lambda n: dict(context=predict(n))), \
                patch.object(control.split.run.channel, "imagine", execute), \
                patch.object(control, "original_grid", grid), control.setting(False), \
                patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True), \
                patch.object(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False)):
            result = control.replay_grid(None, {}, None, None, None)
            self.assertTrue(result["equal_setting_exact"])
            self.assertEqual(opts, [False, True, True, False]*4)


if __name__ == "__main__":
    unittest.main()
