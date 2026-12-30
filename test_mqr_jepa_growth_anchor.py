"""The anchor ablation must preserve the inverse controls and restore the base method."""
import unittest

import torch

from experiments import mqr_jepa_growth_anchor as run
from mqr.jepa import growth_stream as gs
from test_mqr_jepa_growth_stream import random_plan


class AnchorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7125)
        self.plan = random_plan()
        self.metric = gs.Metric(torch.randn(12, 2, dtype=torch.float64), .2)

    def test_restore_original_and_remove_redundant_direction(self):
        original = self.metric.anchor(self.plan)
        with run.intervention():
            z, h = gs.basis(self.plan, self.metric, "fifo", 6)
            self.assertTrue(torch.equal(z, self.plan.path[:, -1].double()))
            self.assertFalse(torch.equal(z, original))
            self.assertFalse(h[:, -1].any())
        self.assertTrue(torch.equal(original, self.metric.anchor(self.plan)))

    def test_same_signed_control_and_cold_start(self):
        book = gs.GrowthStream()
        for i in range(2):
            old = book.begin(i)
            before = old.predict(self.plan)
            controls = old.control(self.plan, self.plan.start)[0]
            with run.intervention():
                now = old.predict(self.plan)
                revised = old.control(self.plan, self.plan.start)[0]
            for m in (gs.ARMS if not i else ("signed", "predicted", "frozen")):
                self.assertTrue(torch.equal(now[m], before[m]))
                self.assertTrue(torch.equal(revised[m], controls[m]))
            if i:
                self.assertFalse(torch.equal(now["dynamic"], before["dynamic"]))
            batch = gs.FirstSolve(self.plan.start, self.plan.path, self.plan.physical, torch.arange(20),
                                  self.plan.start, .2)
            book.commit(i, batch, before)


if __name__ == "__main__":
    unittest.main()
