"""The one-method FIFO matches the registered batch decision at both control widths."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from mqr.jepa.marker_runtime import MarkerRuntime, Path
from test_mqr_jepa_marker_response import make, run


def prepared(d: int = 2, mode: str = "ring") -> tuple:
    v, previous, scale = make(d)
    queue = MarkerRuntime(scale, 3, mode)
    physical = run.src.inverse_transform(v.actions, scale)
    paths = [Path(*(torch.from_numpy(x[:, i].copy()) for x in
                    (v.start, v.predictions, v.actions))) for i in range(2)]
    history = np.repeat(previous[:, None], 5, 1)
    init = ([0, 1, 2], paths[0], history, v.pixels[:, 0], v.pixels[:, 1])
    slots = [0, 2]
    second = Path(*(t[slots] for t in (paths[1].start, paths[1].prediction, paths[1].command)))
    resume = (slots, second, physical[slots, 0, -5:], v.pixels[slots, 2], v.pixels[slots, 1])
    return queue, init, resume, physical, (v, previous, scale)


def prefix(q: MarkerRuntime, init: tuple, u: np.ndarray) -> None:
    assert q.plan(*init) is None
    for i in range(25):
        slots = [0, 1, 2] if i < 7 else [0, 2]
        assert np.array_equal(q.send(u[:, 0, i], slots), u[:, 0, i])


class RuntimeTests(unittest.TestCase):
    def test_typed_live_payload_rejects_changed_fields(self):
        from experiments import mqr_jepa_marker_live as world
        q, init, resume, u, _ = prepared(5)
        prefix(q, init, u)
        result = q.plan(*resume)
        fields = {k:world.base.pack(v) for k, v in result._asdict().items()}
        decoded = world.read_adjustment(fields, 2, 5)
        for a, b in zip(result, decoded, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for field, bad in (("eligible", {"dtype":"<f4"}), ("command", {"shape":[2, 5, 25]}),
                           ("gain", {"sha256":"0"*64})):
            with self.assertRaises(ValueError):
                world.read_adjustment({**fields, field:{**fields[field], **bad}}, 2, 5)
        with self.assertRaises(ValueError):
            world.read_adjustment({k:v for k, v in fields.items() if k != "wanted"}, 2, 5)

    def test_all_modes_shrinking_batches(self):
        for d in (2, 5):
            expected = run.propose(*make(d), "cpu")
            for index, mode in enumerate(run.net.MODES):
                q, init, resume, u, _ = prepared(d, mode)
                prefix(q, init, u)
                self.assertEqual(q.storage()["first_path"], 3*4*(6*192+25*d))
                result = q.plan(*resume)
                self.assertEqual(q.storage()["first_path"], 0)
                self.assertEqual(q.storage()["replacement"], 2*25*d*4)
                for name, data in result._asdict().items():
                    np.testing.assert_array_equal(data.numpy(), expected[name][[0, 2], index])
                for i in range(25):
                    slots = [0, 2] if i < 11 else [0]
                    current = np.full_like(u[:, 1, i], np.nan)
                    current[slots] = u[slots, 1, i]
                    issued = q.send(current, slots)
                    np.testing.assert_array_equal(issued[slots], expected["command"][slots, index, i])
                    np.testing.assert_array_equal(current[slots], u[slots, 1, i])
                    np.testing.assert_array_equal(np.isnan(current), np.isnan(issued))
                with self.assertRaises(ValueError):
                    q.send(current, [0])

    def test_reject_unissued_history_and_slot_revival(self):
        q, init, resume, u, _ = prepared()
        prefix(q, init, u)
        s, path, history, image, goal = resume
        for bad in ([2, 0], [0, 0], [0, 1], [-1, 2], [0, 3]):
            with self.assertRaises(ValueError):
                q.plan(bad, path, history, image, goal)
        with self.assertRaises(ValueError):
            q.plan(s, path, history+1, image, goal)
        with self.assertRaises(ValueError):
            q.plan(s, path, history, image, goal ^ 1)
        q.plan(*resume)
        with self.assertRaises(ValueError):
            q.plan(*resume)
        for bad in ([], [0], [0, 1, 2]):
            with self.assertRaises(ValueError):
                q.send(u[:, 1, 0], bad)
        q.send(u[:, 1, 0], [0, 2])
        q.send(u[:, 1, 1], [2])
        with self.assertRaises(ValueError):
            q.send(u[:, 1, 2], [0, 2])

    def test_first_hit_no_second_solve(self):
        q, init, resume, u, _ = prepared()
        prefix(q, init, u)
        empty = np.full_like(u[:, 0, 0], np.nan)
        self.assertTrue(np.isnan(q.send(empty, [])).all())
        with self.assertRaises(ValueError):
            q.plan(*resume)
        with self.assertRaises(ValueError):
            q.send(u[:, 1, 1], [0])

    def test_fifo_order_and_memory_ownership(self):
        q, init, resume, u, args = prepared()
        expected = run.propose(*args, "cpu")["command"][[0, 2], 0]
        with self.assertRaises(ValueError):
            q.send(u[:, 0, 0], [0, 1, 2])
        q.plan(*init)
        init[1].command.zero_()
        init[1].prediction.fill_(50.)
        init[2].fill(90)
        with self.assertRaises(ValueError):
            q.send(u[:, 0, 1], [0, 1, 2])
        for i in range(25):
            q.send(u[:, 0, i], [0, 1, 2])
        with self.assertRaises(ValueError):
            q.send(u[:, 1, 0], [0, 2])
        result = q.plan(*resume)
        np.testing.assert_array_equal(result.command.numpy(), expected)
        result.command.zero_()
        np.testing.assert_array_equal(q.send(u[:, 1, 0], [0, 2])[[0, 2]], expected[:, 0])

    def test_structural_rejections(self):
        q, init, _, _, _ = prepared()
        for k in ("unknown", "direct"):
            with self.assertRaises(ValueError):
                MarkerRuntime(q.scale, 3, k)
        for scale in (q.scale*0, q.scale*np.nan, q.scale[:, :1]):
            with self.assertRaises(ValueError):
                MarkerRuntime(scale, 3)
        with self.assertRaises(ValueError):
            q.plan(init[0], init[1], init[2], init[3].astype("f"), init[4])
        init[1].prediction[0, 2] = torch.nan
        with self.assertRaises(ValueError):
            q.plan(*init)


if __name__ == "__main__":
    unittest.main()
