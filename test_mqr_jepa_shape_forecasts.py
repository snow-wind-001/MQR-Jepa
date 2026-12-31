import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_shape_forecasts as audit


class ShapeForecasts(unittest.TestCase):
    def example(self) -> dict:
        rng = np.random.default_rng(39012)
        rows = {}
        for block in ("z", "keep", "hold"):
            for k in ("object", "yaw", "speed", "pusher"):
                rows[block+"_"+k] = rng.random((372,8 if block=="z" else 7))
            rows[block+"_geometry"] = (rows[block+"_object"] + rows[block+"_yaw"])/2
        return rows

    def test_time_index_and_hold(self):
        x = self.example()
        obs = audit.scores(x)
        np.testing.assert_array_equal(obs["yaw"], x["keep_yaw"][:,4])
        np.testing.assert_array_equal(obs["gain_object"], x["hold_object"][:,4]-x["keep_object"][:,4])
        np.testing.assert_array_equal(obs["observed_geometry"], x["z_geometry"].mean(1))
        self.assertNotIn("code_mse", obs)

    def test_rejects_incomplete_or_differently_weighted_data(self):
        x = self.example()
        x["keep_pusher"] = x["keep_pusher"][:371]
        with self.assertRaises(ValueError):
            audit.scores(x)
        y = self.example()
        y["z_geometry"] *= .5
        with self.assertRaises(ValueError):
            audit.scores(y)

    def test_full_view_memory_interaction(self):
        views = {}
        for key in ("code","rotated","chosen"):
            for arm in ("bounded","bounded_ring"):
                value = 3. - float(arm=="bounded_ring")*(1.+float(key=="chosen"))
                views[key+"/"+arm] = {w:{"geometry":np.full(372, value)} for w in audit.TRAIN}
        with patch.object(audit.previous.scoring.metric, "contrast", lambda a:float(a.mean())):
            scores = audit.summarize(views)
        self.assertEqual(scores["contrasts"]["geometry"]["ring_interaction_rotated"], -1.)
        del views["code/bounded"]
        with self.assertRaises(ValueError):
            audit.summarize(views)


if __name__ == "__main__":
    unittest.main()
