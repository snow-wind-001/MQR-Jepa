"""Isolation, command prefix causality and pixel supervision without data downloads."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_push_scene_data as data
from analysis import mqr_jepa_push_scene_data as audit


def scene_book() -> dict:
    return dict(allocated=dict(fit=list(range(20)), calibration=[20, 21], diagnostic=[22, 23]),
                roles=dict(fit=list(range(10)), calibration=[10], diagnostic=[11], excluded=[12]),
                inventory=[[i, i//2, 46] for i in range(26)])


class Scenes(unittest.TestCase):
    def test_short_clips_and_calibration(self) -> None:
        clips, colors = data.select(scene_book(), np.full(26, 46), 0)
        self.assertTrue(all(np.all(v[:, 1] == 0) for v in clips.values()))
        self.assertEqual(colors[:, 0].tolist(), list(range(0, 20, 2)))
        pilot, _ = data.select(scene_book(), np.full(26, 46), 1)
        self.assertEqual(np.concatenate(list(pilot.values()))[:, 0].tolist(), list(range(19)))

    def test_disjoint_video_ids_are_not_enough(self) -> None:
        for which in ("overlap", "excluded", "duplicate", "short", "negative"):
            book = deepcopy(scene_book())
            length = np.full(26, 46)
            if which == "overlap":
                book["roles"]["fit"].append(11)
                book["inventory"][19][1] = 11
            elif which == "excluded":
                book["roles"]["excluded"].append(0)
            elif which == "duplicate":
                book["allocated"]["fit"].append(19)
            elif which == "short":
                length[21] = 45
            else:
                book["allocated"]["diagnostic"] = [-1, 22, 23]
            with self.subTest(which=which), self.assertRaises(ValueError):
                data.select(book, length, 0)

    def test_action_dependencies(self) -> None:
        from sklearn.preprocessing import StandardScaler
        u = np.random.default_rng(3).normal(size=(2, 45, 2)).astype("f")
        scaler = StandardScaler().fit(u.reshape(-1, 2))
        scale = np.stack([scaler.mean_, scaler.scale_])
        ref = data.standard(u, scale)
        np.testing.assert_array_equal(ref, audit.windows(u, scaler))
        for i in range(45):
            a = u.copy()
            a[0, i] += 2
            changed = (data.standard(a, scale) != ref).any(-1)
            np.testing.assert_array_equal(changed[0], np.add.outer(np.arange(5), np.arange(5)) == i//5)
            self.assertFalse(changed[1].any())
        with self.assertRaises(ValueError):
            data.standard(u[:, :-1], scale)

    def test_rollout_never_reads_a_later_frame(self) -> None:
        class Dummy:
            def rollout(self, info, actions):
                head = info["emb"]
                val = actions[..., :1].cumsum(2)+head
                return {"predicted_emb": torch.cat([head, val], dim=2)}
        z, u = torch.zeros(2, 10, 192), torch.zeros(2, 5, 5, 10)
        y = audit.rollout(Dummy(), z, u)
        z[:, 5:] = torch.nan
        u[0, 3, 4] = 1.
        after = audit.rollout(Dummy(), z, u)
        self.assertEqual((y != after).any(-1).nonzero().tolist(), [[0, 3, 4]])

    def test_masks_preserve_disconnected_parts(self) -> None:
        frames = np.zeros((1, 10, 224, 224, 3), np.uint8)
        colors = np.array([[203.5, 59.5, 35.5], [35.5, 203.5, 59.5]])
        frames[:, :, 1:8, 1:9] = colors[0]
        frames[:, :, 10:16, 15:18] = colors[0]
        frames[:, :, 64:84, 31:52] = colors[1]
        stored = data.teacher(data.regions.Segmenter(colors), frames)
        values, truth = audit.labels(frames, colors)
        self.assertEqual(values[0, 0, 0, 2], 74)
        np.testing.assert_allclose(values, stored["measured"], rtol=0., atol=1.e-10)
        np.testing.assert_array_equal(np.unpackbits(stored["binary"], axis=-1), truth)


if __name__ == "__main__":
    unittest.main()
