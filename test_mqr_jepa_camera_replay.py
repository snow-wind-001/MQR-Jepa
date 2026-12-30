"""Counterexamples for common-cause routing and the chronological replay verifier."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_camera_memory as score
from analysis import mqr_jepa_camera_replay as audit
from experiments import mqr_jepa_camera_memory as run


class CameraReplayTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(22007)
        self.scale = np.array([[.2, -.1], [1.5, 1.8]])
        self.meta = dict(scale=self.scale.tolist(), stops=[0]*20+[17]*80)

    def table(self):
        def random(*shape):
            return self.rng.normal(size=shape).astype(np.float32)

        return dict(start=random(120, 11), goal=random(120, 11), path=random(120, 5, 11),
                    commands=random(120, 5, 10), slots=np.arange(20),
                    rgb_mean=random(120, 3), borders=random(120, 36))

    def test_all_branches_are_reconstructed_and_drift_fails(self):
        fields = self.table()
        batch, app, cold = run.physical_input(fields, self.scale, "cpu")
        heads, diagnostics = run.cm.fit_readouts(*cold)
        with patch.object(audit.run, "load", return_value={k: v.numpy() for k, v in heads.items()}):
            ref, error = audit.readout(fields, self.scale, dict(heads={}, diagnostics=diagnostics), "toy")
        self.assertLess(error, 1.e-10)
        history = {}
        banks = {k: run.cm.CameraBank.cold(app) for k in run.cm.BANKS}
        cold_plans = dict(physical=np.repeat(batch.second.numpy()[None], len(run.cm.ARMS), 0))
        audit.audit_step(fields, self.meta, dict(before={}, after=run.describe(banks)), cold_plans, ref, history, 0)
        for i, angle in enumerate((.45, .43, .42, -.38, -.35, .4), 1):
            fields = self.table()
            batch, app, _ = run.physical_input(fields, self.scale, "cpu")
            a = batch.first.double().sum(1).numpy()
            v = audit.complex_xy(a)*(np.exp(-1.j*angle)-1.)
            residual = np.stack((v.real, v.imag), 1)@np.linalg.pinv(ref["adaptive"])
            fields["start"][100:] = fields["path"][:20, -1]+residual
            batch, app, _ = run.physical_input(fields, self.scale, "cpu")
            arrays = run.cm.decide(batch, heads, banks)
            before = run.describe(banks)
            banks = {k: banks[k].advance(run.cm.observe(v, app))
                     for k, v in zip(run.cm.BANKS, arrays["evidence"], strict=True)}
            plans = {k: v.numpy() for k, v in arrays.items()}
            log = dict(before=before, after=run.describe(banks))
            if i == 5:
                plans["physical"][1, 0, 0, 0] += 1.
                with self.assertRaisesRegex(ValueError, "Unverified camera commands"):
                    audit.audit_step(fields, self.meta, log, plans, ref, history, i)
                plans = {k: v.numpy() for k, v in run.cm.decide(batch, heads, prior).items()}
            audit.audit_step(fields, self.meta, log, plans, ref, history, i)
            prior = banks
        self.assertEqual(history["adaptive"].created, [0, 2, 5])
        self.assertTrue(plans["routes"][0, :, 2].any())

    def test_no_quiet_credit_if_intervening_condition_read_the_old_slot(self):
        slot = dict(angle=.4, appearance=[2.]*39)
        logs = [dict(after=dict(adaptive=dict(slots=[slot, slot], active=0))) for _ in range(6)]

        def simulate(misroute, early=False):
            class Trace:
                created = [0, 2]
            rows = []
            for i in range(6):
                awake = i in (3, 5) or (i == 4 and misroute)
                rows.append(dict(batch=i, early=int(early and i == 5), slot=int(awake), dormant=(i == 5),
                                 version=score.revision_id(slot),
                                 results={m: dict(vs_bank=26) for m in ("clear", "neutral")}))
            score.history(logs, rows, Trace(), "ABBBCB")
            return rows[-1]

        self.assertTrue(simulate(False)["strict"])
        self.assertTrue(simulate(False)["quiet_active"])
        logs[4]["after"]["adaptive"]["active"] = 1
        self.assertTrue(simulate(False)["strict"])
        self.assertFalse(simulate(False)["quiet_active"])
        self.assertFalse(simulate(True)["strict"])
        self.assertTrue(simulate(True)["loose"])
        self.assertTrue(simulate(False, True)["revisit"])
        self.assertNotIn("strict", simulate(False, True))


if __name__ == "__main__":
    unittest.main()
