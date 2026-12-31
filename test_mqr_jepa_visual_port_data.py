"""Reacher visual-port source isolation, motor timing and prefix tests with fake inputs."""
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_visual_port_data as study


class Predictor:
    def action_encoder(self, commands):
        return commands.sum(-1, keepdim=True)

    def predict(self, z, h):
        return z+h


class VisualClips(unittest.TestCase):
    def test_exclusions_and_single_recording(self) -> None:
        old = {k: np.c_[np.arange(12)+12*j, np.zeros(12, int)] for j, k in
               enumerate(("fit", "dev", "pilot"))}
        out = study.sample(old, np.array([2, 15, 24]), 0)
        for k, gone in (("fit", 2), ("dev", 15)):
            self.assertEqual(len(out[k]), 11)
            self.assertNotIn(gone, out[k][:, 0])
            self.assertTrue(np.all((out[k][:, 1] >= 0) & (out[k][:, 1] <= 150)))
        pilot = study.sample(old, np.array([2, 15, 24]), 1)
        np.testing.assert_array_equal(pilot["dev"][:, 0], np.arange(29, 33))
        old["dev"][4] = old["fit"][6]
        with self.assertRaises(ValueError):
            study.sample(old, np.array([6]), 0)

    def test_final_clip_never_reads_nan_or_physical_state(self) -> None:
        commands = np.arange(402).reshape(201, 2)/402
        commands[-1] = np.nan
        images = np.broadcast_to(np.arange(201, dtype=np.uint8)[:, None, None, None], (201, 224, 224, 3))
        source = {"pixels": images, "action": commands}
        x, u = study.observations(source, np.array([[0, 150]]))
        np.testing.assert_array_equal(u[0], commands[150:200])
        np.testing.assert_array_equal(x[0, :, 0, 0, 0], np.arange(150, 201))
        with self.assertRaises(ValueError):
            study.observations(source, np.array([[0, 151]]))
        with self.assertRaises(ValueError):
            study.observations(source, np.array([[-1, 100]]))

    def test_action_layout(self) -> None:
        rng = np.random.default_rng(32)
        u = rng.uniform(-1., 1., (7, 50, 2))
        units = np.array([[.4, .3], [.5, 2.]])
        windows = study.windows(u, units)
        for j in range(6):
            expected = ((u[:, j*5:j*5+25]-units[0])/units[1]).astype("f")
            np.testing.assert_array_equal(expected, windows[:, j].reshape(-1, 25, 2))
        u[0, 49, 1] = np.nan
        with self.assertRaises(ValueError):
            study.windows(u, units)

    def test_no_later_image_or_future_input_in_a_prefix(self) -> None:
        g = torch.Generator().manual_seed(41)
        z = torch.randn(5, 6, 192, generator=g)
        u = torch.randn(5, 6, 5, 10, generator=g)
        a = study.forecast(Predictor(), z, u)
        z[1:] += 800
        z[0, 1:] += 400
        u[0, 0, 3:] += 100
        b = study.forecast(Predictor(), z, u)
        self.assertTrue(torch.equal(a[0, 0, :3], b[0, 0, :3]))
        self.assertFalse(torch.equal(a[0, 0, 3:], b[0, 0, 3:]))
        self.assertFalse(torch.equal(a[1], b[1]))


if __name__ == "__main__":
    unittest.main()
