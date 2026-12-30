"""Independent checks of the two paths from commands to real-video forecasts."""
import unittest

import numpy as np

from analysis import mqr_jepa_predictor_real_channels as channels
from mqr.jepa.conditional_readout import SequentialRidge


class ChannelTest(unittest.TestCase):
    def test_wrong_never_crosses_groups(self):
        ids = np.repeat(np.arange(136), 1+np.arange(136) % 7)
        starts = np.column_stack((ids, np.arange(len(ids))))
        idx = channels.remap(starts)
        group = np.searchsorted([80, 104, 122], ids, side="right")
        self.assertTrue((ids != ids[idx]).all())
        np.testing.assert_array_equal(group[idx], group)
        np.testing.assert_array_equal(idx, channels.run.negative_indices(starts))

    def test_wrong_commands_do_not_reuse_pooled_indices(self):
        rng = np.random.default_rng(433)
        starts = np.column_stack((np.arange(104, 136), np.zeros(32, dtype=int)))
        raw = rng.normal(size=(32, 50, 2))
        stats = np.array([[.2, -.7], [.83, .44]])
        original = ((raw-stats[0])/stats[1]).reshape(32, 10, 10).astype("f4")
        values = channels.commands(dict(starts=starts, raw=raw, statistics=stats, actions=original,
                                        wrong_raw=np.full_like(raw, np.inf), zero_raw=np.zeros_like(raw)))
        np.testing.assert_array_equal(values["wrong"][18], raw[-1, 25:])
        np.testing.assert_array_equal(values["wrong"][0], raw[17, 25:])
        self.assertFalse(values["zero"].any())

    def test_cross_channel_identity(self):
        rng = np.random.default_rng(111)
        x = rng.normal(size=(100, 3, 14))
        y = rng.normal(size=(100, 3, 6))
        current = rng.normal(size=(100, 6))
        head = SequentialRidge()
        head.submit(0, x, current)
        head.learn(0, y)
        head.freeze()
        U = rng.normal(size=(100, 25, 2))
        P = rng.normal(size=y.shape)
        alternate = channels.estimates(head, current, U, -U, P, -P)
        delta, err = channels.effects(y, alternate)
        self.assertLess(err, 1.e-12)
        self.assertGreater(np.abs(delta["interaction"]).max(), 0.)
        for key, args in (("command", (U, U, P, -P)), ("forecast", (U, -U, P, P))):
            result = channels.estimates(head, current, *args)
            np.testing.assert_array_equal(result["correct"], result[key])
            np.testing.assert_array_equal(channels.effects(y, result)[0][key], 0.)


if __name__ == "__main__":
    unittest.main()
