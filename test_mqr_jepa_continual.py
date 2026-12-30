"""Unit tests for MQR x JEPA continual protection, 7-write collision vs readout expansion, and Go24 admission."""

from __future__ import annotations

import math
import unittest

import torch

from mqr.jepa.continual import (
    ContinualConfig,
    ContinualMQRJEPAController,
    RingReadoutBank,
    evaluate_go24_cumulative_admission,
)


def _make_sign_quartets(seed: int, n_quartets: int, length: int, rule: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate exact [4*n_quartets, 2, length] signed event sequences and binary labels in {-1, +1}."""
    gen = torch.Generator().manual_seed(seed)
    cells = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    xs, ys = [], []
    for _ in range(n_quartets):
        base = torch.where(torch.randint(0, 2, (2, length), generator=gen).bool(), 1.0, -1.0).double()
        for a, b in cells:
            row = base.clone()
            if rule == "A":
                row[0, 1] = a
                row[1, 4] = b
                label = a
            elif rule == "C":
                row[0, 1] = a
                row[1, 4] = b
                label = -a
            elif rule == "D":
                row[0, 0] = a
                row[1, 5] = b
                label = a * b
            elif rule == "E7":
                # 7 writes: first write row[0, 0] vs last write row[0, 6] collide when theta=0 (Q^6=-I)
                row[0, 0] = a
                row[0, 6] = b
                label = a
            else:
                raise ValueError(rule)
            xs.append(row)
            ys.append(label)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float64)


class TestContinualProtectionAndCapacity(unittest.TestCase):
    """Verify exact halfspace protection, 7-write collision mechanics, and structural discrimination."""

    def test_seven_write_collision_on_zero_offset_ring_and_resolution(self) -> None:
        # On 7 writes with zero offset, Q^6 = -I collides write 0 and write 6 into (b_7 - b_1)
        bank = RingReadoutBank(ring_dim=6, n_channels=2, n_rings=1)
        x, y = _make_sign_quartets(seed=11, n_quartets=32, length=7, rule="E7")
        f_zero = bank.encode_ring(x, 0)
        # Rows 0 (a=-1,b=-1) and 3 (a=+1,b=+1) have identical b_7 - b_1 = 0 -> identical ring state!
        diff_03 = (f_zero[0, 0] - f_zero[3, 0]).abs().max()
        self.assertLess(float(diff_03), 1e-12)
        # Therefore ANY linear readout on ring 0 (theta=0) has at most 75% accuracy on E7!
        feats0 = bank.readout_features(x, 0)[:, :12]
        beta0 = torch.linalg.lstsq(feats0, y, driver="gelsd").solution
        acc0 = float((((feats0 @ beta0) > 0) == (y > 0)).double().mean())
        self.assertLessEqual(acc0, 0.76)

        # Growing a ring with pi/8 offset breaks Q^6 = -I and allows 100% exact linear recovery!
        new_r = bank.grow_ring(offset=math.pi / 8.0)
        feats1 = bank.readout_features(x, new_r)[:, :24]
        beta1 = torch.linalg.lstsq(feats1, y, driver="gelsd").solution
        acc1 = float((((feats1 @ beta1) > 0) == (y > 0)).double().mean())
        self.assertEqual(acc1, 1.0)
        self.assertLess(float(((feats1 @ beta1) - y).pow(2).mean()), 1e-24)

        # Adding 1 DC scalar slot ALSO breaks the collision and yields 100% exact linear recovery!
        bank_sc = RingReadoutBank(ring_dim=6, n_channels=2, n_rings=1)
        bank_sc.add_scalar_slot(1)
        fsc = bank_sc.readout_features(x, 0)
        lin_sc = torch.cat([fsc[:, :12], fsc[:, -2:]], dim=1)
        beta_sc = torch.linalg.lstsq(lin_sc, y, driver="gelsd").solution
        acc_sc = float((((lin_sc @ beta_sc) > 0) == (y > 0)).double().mean())
        self.assertEqual(acc_sc, 1.0)
        self.assertLess(float(((lin_sc @ beta_sc) - y).pow(2).mean()), 1e-24)

    def test_projected_guard_preserves_anchors_under_conflict(self) -> None:
        x_a, y_a = _make_sign_quartets(seed=21, n_quartets=16, length=6, rule="A")
        x_c, y_c = _make_sign_quartets(seed=22, n_quartets=16, length=6, rule="C")
        x_a_test, y_a_test = _make_sign_quartets(seed=23, n_quartets=16, length=6, rule="A")

        unp = ContinualMQRJEPAController(ContinualConfig(protection="unprotected", structure_mode="fixed_single"))
        grd = ContinualMQRJEPAController(ContinualConfig(protection="projected_guard", structure_mode="fixed_single"))

        for ctrl in (unp, grd):
            for w in range(4):
                sl = slice(w * 16, (w + 1) * 16)
                ctrl.online_window(x_a[sl], y_a[sl], task_id=0, n_inner_steps=6)
            ctrl.anchor_old_tasks(x_a[:16], y_a[:16], torch.zeros(16, dtype=torch.long))
            self.assertEqual(ctrl.grade(x_a_test, y_a_test, task_id=0)["accuracy"], 1.0)

        # Feed directly opposite task C onto the SAME readout:
        # 1) Unprotected violates saved anchors AND collapses on unsaved A.
        # 2) projected_guard strictly preserves ALL 16 saved anchors (min_slack >= 0, acc == 1.0),
        #    while demonstrating Section 07's finding that 16 anchors in 48D do not guarantee
        #    full unsaved-domain retention under antipodal updates on a shared readout!
        for w in range(4):
            sl = slice(w * 16, (w + 1) * 16)
            unp.online_window(x_c[sl], y_c[sl], task_id=0, n_inner_steps=6)
            grd.online_window(x_c[sl], y_c[sl], task_id=0, n_inner_steps=6)

        unp_anc, _, _ = unp.bank.logits_and_jacobian(unp.anchors.events, unp.anchors.route_ids)
        grd_anc, _, _ = grd.bank.logits_and_jacobian(grd.anchors.events, grd.anchors.route_ids)
        self.assertLess(float((unp_anc * unp.anchors.y - unp.anchors.floor).min()), -0.1)
        self.assertGreaterEqual(float((grd_anc * grd.anchors.y - grd.anchors.floor).min()), -1e-7)
        self.assertEqual(float(((grd_anc > 0) == (grd.anchors.y > 0)).double().mean()), 1.0)

        # And when paired with dynamic readout expansion (Section 07), projected_guard keeps
        # BOTH saved anchors AND unsaved old-task A at 100% while learning C to 100%!
        dyn = ContinualMQRJEPAController(ContinualConfig(protection="projected_guard", structure_mode="dynamic"))
        for w in range(4):
            sl = slice(w * 16, (w + 1) * 16)
            dyn.online_window(x_a[sl], y_a[sl], task_id=0, n_inner_steps=6)
        dyn.anchor_old_tasks(x_a[:16], y_a[:16], torch.zeros(16, dtype=torch.long))
        dyn.online_window(
            x_c[:16], y_c[:16], task_id=2,
            monitor_new=(x_c[16:32], y_c[16:32]),
            monitor_old=(x_a[16:32], y_a[16:32]),
            allow_structural_search=True,
            n_inner_steps=8,
        )
        self.assertEqual(dyn.grade(x_a_test, y_a_test, task_id=0)["accuracy"], 1.0)
        self.assertEqual(dyn.grade(x_c[32:64], y_c[32:64], task_id=2)["accuracy"], 1.0)

    def test_dynamic_controller_restraint_on_D_and_growth_on_E7(self) -> None:
        # Scenario 3a (Task D): readout suffices -> controller chooses add_readout (1 ring!)
        x_a, y_a = _make_sign_quartets(seed=31, n_quartets=16, length=6, rule="A")
        x_d, y_d = _make_sign_quartets(seed=32, n_quartets=8, length=6, rule="D")
        ctrl_d = ContinualMQRJEPAController(ContinualConfig(protection="projected_guard", structure_mode="dynamic"))
        for w in range(4):
            sl = slice(w * 16, (w + 1) * 16)
            ctrl_d.online_window(x_a[sl], y_a[sl], task_id=0, n_inner_steps=6)
        ctrl_d.anchor_old_tasks(x_a[:16], y_a[:16], torch.zeros(16, dtype=torch.long))
        rec_d = ctrl_d.online_window(
            x_d[:16], y_d[:16], task_id=3,
            monitor_new=(x_d[16:32], y_d[16:32]),
            monitor_old=(x_a[16:32], y_a[16:32]),
            allow_structural_search=True,
            n_inner_steps=8,
        )
        self.assertEqual(rec_d["operation"], "add_readout")
        self.assertEqual(ctrl_d.bank.n_rings, 1)
        self.assertEqual(ctrl_d.bank.extra_scalars, 0)

        # Scenario 3b (Task E7): 7-write collision -> add_readout cannot exceed 75% (paired_min <= 0.5),
        # while add_scalar (DC mode) and grow_ring (2nd ring) achieve 100%!
        x_a7, y_a7 = _make_sign_quartets(seed=41, n_quartets=16, length=7, rule="A")
        x_e7, y_e7 = _make_sign_quartets(seed=42, n_quartets=16, length=7, rule="E7")
        ctrl_e = ContinualMQRJEPAController(ContinualConfig(protection="projected_guard", structure_mode="dynamic"))
        for w in range(4):
            sl = slice(w * 16, (w + 1) * 16)
            ctrl_e.online_window(x_a7[sl], y_a7[sl], task_id=0, n_inner_steps=6)
        ctrl_e.anchor_old_tasks(x_a7[:16], y_a7[:16], torch.zeros(16, dtype=torch.long))
        rec_e = ctrl_e.online_window(
            x_e7[:32], y_e7[:32], task_id=4,
            monitor_new=(x_e7[32:64], y_e7[32:64]),
            monitor_old=(x_a7[32:64], y_a7[32:64]),
            allow_structural_search=True,
            n_inner_steps=25,
        )
        self.assertIn(rec_e["operation"], ("add_scalar", "grow_ring"))
        self.assertGreater(ctrl_e.grade(x_e7[32:64], y_e7[32:64], task_id=4)["accuracy"], 0.90)

    def test_go24_cumulative_admission_recovers_balanced_seed_without_oracle(self) -> None:
        from experiments import go23_expansion as study
        from experiments import go24_review as g24

        source = study.stream(23001)
        conds, _ = g24.conditions(source)
        # On balanced seed 23001, baseline single-window admission fails joint (0), while cumulative succeeds!
        res_single = evaluate_go24_cumulative_admission(conds["balanced"], arm="combined", max_obs_windows=1)
        res_cum = evaluate_go24_cumulative_admission(conds["balanced"], arm="combined", max_obs_windows=4)
        self.assertFalse(res_single["joint"])
        self.assertTrue(res_cum["joint"])
        # Zero extra feedback or monitoring labels vs single-window baseline!
        self.assertEqual(res_cum["labels"], res_single["labels"])
        self.assertEqual(res_cum["old_min"], 1.0)


if __name__ == "__main__":
    unittest.main()
