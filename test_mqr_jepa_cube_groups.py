"""Isolated layout and replay integrity checks for the Cube audit."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_cube_models as audit


class CubeReplayTests(unittest.TestCase):
    def test_offsets_match_real_histories(self):
        gen = torch.Generator().manual_seed(1747)
        for batch in (1, 2, 100):
            for paper in (False, True):
                old = torch.randn(batch, 1, 25, generator=gen)
                history = old
                plan = []
                for i in range(5):
                    direct = history[:, -1:]
                    explicit = audit.tail(old, plan, paper)
                    self.assertTrue(torch.equal(direct, explicit))
                    self.assertEqual(explicit.stride(), direct.stride())
                    self.assertEqual(explicit.storage_offset(), 25*i)
                    action = torch.randn(batch, 25, generator=gen)
                    new = history.clone()
                    if not paper:
                        new[:, -1] = action
                    history = torch.cat((new, action[:, None]), 1)
                    plan.append(action)

    def example(self):
        scale = np.stack((np.zeros(5), np.ones(5)))
        base = dict(task="cube", starts=[[i,1] for i in range(100)], train_seed=42, eval_seed=0,
                    trace={"action_statistics_sha256":audit.digest(scale)})
        first = dict(actions=np.arange(12))
        log = dict(slots=[11, 13], inputs={"goal":"rgb"})
        live = dict(rgb=np.arange(10))
        plan = dict(stops=np.full(100, 50), sent=np.zeros((100, 50, 5)))
        args = (None, None, base, first, log, dict(live=live, ring=plan), scale)
        data = audit.groups.signature(base, first, log, live, plan, scale)
        index = {audit.groups.token(base, "ring"):dict(inputs=deepcopy(data),
                 report=dict(live=2, max_position_error=1.e-10), trace=dict(resets=102, states="a"*64))}
        return index, args

    def test_exact_receipt_once(self):
        rows, args = self.example()
        book = audit.groups.Receipts(rows)
        self.assertEqual(book.physical(*args), dict(live=2, max_position_error=1.e-10))
        self.assertFalse(book.rows)
        with self.assertRaises(ValueError):
            book.physical(*args)

    def test_reject_different_slot_image_stop_and_command(self):
        for item in ("slots", "rgb", "stops", "sent", "starts", "first"):
            rows, args = self.example()
            if item == "slots":
                args[4]["slots"].reverse()
            elif item == "starts":
                args[2]["starts"][4][0] += 1
            elif item == "first":
                args[3]["actions"][1] += 1
            elif item == "rgb":
                args[5]["live"]["rgb"][0] += 1
            else:
                args[5]["ring"][item][0] -= 1
            with self.assertRaises(ValueError):
                audit.groups.Receipts(rows).physical(*args)

    def test_truncated_reset_fails(self):
        rows, args = self.example()
        next(iter(rows.values()))["trace"]["resets"] = 100
        with self.assertRaises(ValueError):
            audit.groups.Receipts(rows).physical(*args)


if __name__ == "__main__":
    unittest.main()
