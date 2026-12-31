import unittest

import numpy as np
import torch

from mqr.jepa import shape_lift, visual_content
from mqr.jepa.shape_encoder import ShapeEncoder, choose


class ShapeEncoderTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(75009)
        self.calibration = dict(center=rng.normal(size=192), scale=rng.uniform(.05, 1., 192),
                                active=rng.random((56, 56)) > .25,
                                centers=rng.uniform(0., 255., (5, 3)))
        for name in ("raw", "low"):
            self.calibration[name + "_mean"] = rng.normal(size=(4, 16))
            self.calibration[name + "_scale"] = rng.uniform(.1, 2., (4, 16))
        self.rgb = rng.integers(0, 256, size=(3, 224, 224, 3), dtype=np.uint8)

    def make(self, view: str):
        model = ShapeEncoder(self.calibration, (.48, .45, .40), (.23, .21, .22), view)
        pixels = (torch.tensor(self.rgb).permute(0, 3, 1, 2)/255. - model.mean)/model.std
        return model, pixels

    def test_cached_and_deployed_coordinates_match(self):
        data = self.calibration
        scale = visual_content.ImageScale(data["center"], data["scale"])
        code = torch.tensor(scale.transform(visual_content.image_code(self.rgb))).double()
        for view in ("low_full", "raw_full", "rotated"):
            model, x = self.make(view)
            params = model.chart()
            expected = {"low_full":params.encode(code), "raw_full":params.encode(
                code, shape_lift.shrink(torch.from_numpy(self.rgb))), "rotated":params.chart.rotate(code)}[view]
            actual = model(x).last_hidden_state
            self.assertEqual(actual.shape, (3, 1, 192))
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual[:, 0], expected.float(), atol=2.e-6, rtol=0.)

    def test_no_batch_information_or_adaptation(self):
        for view in ("low_full", "raw_full"):
            model, x = self.make(view)
            self.assertFalse(list(model.parameters()))
            old = {key:val.clone() for key,val in model.state_dict().items()}
            first = model(x).last_hidden_state[0]
            second = model(x[:1]).last_hidden_state[0]
            torch.testing.assert_close(first, second, rtol=0., atol=1.e-6)
            self.assertTrue(all(torch.equal(model.state_dict()[k], v) for k,v in old.items()))

    def test_gate_checks_both_positions_and_prefers_low(self):
        a = dict(object=.3, pusher=.2, yaw=.8, geometry=.55)
        b = dict(object=.3, pusher=.2, yaw=.6, geometry=.45)
        scores = dict(rows=dict(code=a, low_full=b.copy(), raw_full=b.copy()),
                      decisions=dict(low_full=True, raw_full=True))
        self.assertEqual(choose(scores), "low_full")
        scores["rows"]["low_full"]["pusher"] += .021
        with self.assertRaises(ValueError):
            choose(scores)
        scores["decisions"]["low_full"] = False
        self.assertEqual(choose(scores), "raw_full")
        scores["rows"]["raw_full"]["object"] += .03
        scores["decisions"]["raw_full"] = False
        self.assertIsNone(choose(scores))

    def test_non_byte_or_untested_branch(self):
        with self.assertRaises(ValueError):
            self.make("complete_full")
        model, x = self.make("raw_full")
        with self.assertRaises(ValueError):
            model(x+.0004)
        self.calibration["raw_scale"][0, 0] = 0.
        with self.assertRaises(ValueError):
            self.make("raw_full")

    def test_checkpoint_rejects_a_view_change_through_parent(self):
        first = torch.nn.Sequential(self.make("low_full")[0])
        second = torch.nn.Sequential(self.make("raw_full")[0])
        bad = first.state_dict()
        with self.assertRaises(RuntimeError):
            second.load_state_dict(bad)
        self.assertEqual(second[0].view, "raw_full")
        self.assertEqual(second[0].view_id.item(), 1)
        first.load_state_dict(bad)
        bad.pop("0.view_id")
        with self.assertRaises(RuntimeError):
            first.load_state_dict(bad, strict=False)


if __name__ == "__main__":
    unittest.main()
