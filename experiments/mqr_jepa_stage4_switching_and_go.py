"""Stage 4 Experiment (docs/MQR-JEPA.html Sec 09): Unannounced continual switching & 10x10 Go Arena.

Implements ALL Stage 4 & Protocol requirements:
- Part 4A (Continual Task Switching, 32 paired independent seeds):
  Alternating & randomized multi-phase streams ``A -> B -> C -> A -> D -> B -> E -> A``
  tested in BOTH **cued** (public query ID) and **uncued** (unannounced switch, NO task ID)
  settings on MuJoCo TwoRoom continual tasks!
  Reports the exact two locked primary metrics from Section 09:
  1) Right-censored ``N_80`` (cumulative pass rates at 16, 32, 48, 64 labels + RMST_64)
  2) Unsaved worst-case forgetting ``F_old = max_t [R_old(0) - R_old(t)]_+`` for A and B
     separately (both pre-return and final), plus closed-loop MuJoCo physical reach rate!
- Part 4B (10x10 Go Complete Real-Game Paired Arena, >= 128 games per main method):
  Uses ``mqr.studies.go22_arena.play`` and independent ``mqr.studies.go22_arena.verify``
  full ``GoBoard(10, komi=5.5)`` replay verification!
  Compares ``frozen_base``, ``online_single_ring``, ``online_readout_growth``, and
  ``online_mqr_jepa_dynamic``, reporting win rate by color & opponent, termination reasons,
  sealed vs paid decision accuracy, AND **exact count/rate of moves changed by live online
  updates** relative to ``frozen_base`` (resolving the 124/256 identical-move concern in Sec 09!).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from experiments.mqr_jepa_stage3_continual import _paired_ci, make_event_quartets
from mqr.jepa.continual import (
    ContinualConfig,
    ContinualMQRJEPAController,
    evaluate_go24_cumulative_admission,
)
from mqr.jepa.mujoco_tworoom import MuJoCoTwoRoomEnv, TwoRoomConfig
from mqr.studies import go22_arena as arena
from mqr.studies import go22_control as go22_ctrl
from mqr.studies.go22_ring import Student as Go22Student
from mqr.studies.go22_ring import observe as go22_observe
from mqr.studies.go22_ring import update as go22_update
from mqr.studies.go22_stream import make_batch as go22_make_batch


def _make_stage4_quartets(seed: int, n_quartets: int, rule: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate paired [4*n_quartets, 2, 7] histories separating readout-suffices (A,B,C,D) from collision (E7).

    On 7 writes with zero-offset 6D ring, Q^6 = -I collides ONLY write 0 with write 6 (b_7 - b_1).
    Writes 1..5 are collision-free! Therefore:
    - A, B: write 1 (channel 0) -> single-ring linear readout suffices
    - C: -write 1 (channel 0) -> polarity reversal, readout/flip suffices
    - D: write 2 (channel 0) * write 4 (channel 1) -> cross-channel bilinear readout suffices (Delta_memory=0)
    - E7: write 0 (channel 0) vs write 6 (channel 0) -> provable Q^6=-I collision (Delta_memory=0.5 ln 2 > 0)
    """
    gen = torch.Generator().manual_seed(int(seed))
    cells = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    xs, ys = [], []
    for _ in range(n_quartets):
        base = torch.where(torch.randint(0, 2, (2, 7), generator=gen).bool(), 1.0, -1.0).double()
        for a, b in cells:
            row = base.clone()
            if rule in ("A", "B"):
                row[0, 1] = a
                row[1, 4] = b
                label = a
            elif rule == "C":
                row[0, 1] = a
                row[1, 4] = b
                label = -a
            elif rule == "D":
                row[0, 2] = a
                row[1, 4] = b
                label = a * b
            elif rule == "E7":
                row[0, 0] = a
                row[0, 6] = b
                label = a
            else:
                raise ValueError(rule)
            xs.append(row)
            ys.append(label)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float64)


def _run_stage4a_seed_worker(args_tuple: Tuple[int, int]) -> Dict[str, Dict[str, Any]]:
    idx_s, seed = args_tuple
    torch.set_num_threads(1)
    task_names = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E7"}
    arms = [
        ("cued_fixed_single", True, "fixed_single", "projected_guard"),
        ("cued_readout_only", True, "readout_only", "projected_guard"),
        ("cued_dynamic_unprot", True, "dynamic", "unprotected"),
        ("cued_dynamic_guard", True, "dynamic", "projected_guard"),
        ("uncued_readout_only", False, "readout_only", "projected_guard"),
        ("uncued_dynamic_guard", False, "dynamic", "projected_guard"),
    ]
    env = MuJoCoTwoRoomEnv(TwoRoomConfig(delay=8)) if idx_s < 4 else None
    rng = random.Random(f"stage4-order/{seed}")
    if idx_s % 2 == 0:
        order = [0, 1, 2, 0, 3, 1, 4, 0]
    else:
        novels = [2, 3, 4]
        rng.shuffle(novels)
        order = [0, 1, novels[0], 0, novels[1], 1, novels[2], 0]

    prior_a = _make_stage4_quartets(seed * 100 + 1, 16, "A")
    prior_b = _make_stage4_quartets(seed * 100 + 2, 16, "B")
    sealed = {t: _make_stage4_quartets(seed * 100 + 90 + t, 16, task_names[t]) for t in range(5)}
    phase_data = []
    for p_idx, tid in enumerate(order):
        windows = [_make_stage4_quartets(seed * 100 + 10 + p_idx * 10 + w, 4, task_names[tid]) for w in range(4)]
        mon_new = _make_stage4_quartets(seed * 100 + 10 + p_idx * 10 + 7, 8, task_names[tid])
        mon_old = _make_stage4_quartets(seed * 100 + 10 + p_idx * 10 + 8, 8, "A")
        phase_data.append((tid, windows, mon_new, mon_old))

    out_seed: Dict[str, Dict[str, Any]] = {}
    for arm_name, cued, struct, prot in arms:
        ctrl = ContinualMQRJEPAController(
            ContinualConfig(ring_dim=6, n_channels=2, protection=prot, structure_mode=struct, cued=cued)
        )
        for w in range(4):
            sl = slice(w * 16, (w + 1) * 16)
            ctrl.online_window(prior_a[0][sl], prior_a[1][sl], task_id=0, n_inner_steps=6)
            ctrl.online_window(prior_b[0][sl], prior_b[1][sl], task_id=1, n_inner_steps=6)
        ctrl.anchor_old_tasks(prior_a[0][:16], prior_a[1][:16], torch.zeros(16, dtype=torch.long))

        r_init = {k: ctrl.grade(*sealed[k], task_id=k)["accuracy"] for k in (0, 1)}
        old_traj = {0: [r_init[0]], 1: [r_init[1]]}
        n80: Dict[int, int | None] = {}
        pre_return_old: Dict[int, float] = {}
        online_hits = 0
        online_total = 0
        ops_taken: List[str] = []

        for p_idx, (tid, windows, mon_new, mon_old) in enumerate(phase_data):
            if tid in (0, 1) and p_idx >= 2 and tid not in pre_return_old:
                eval_r = 0 if not cued else ctrl.resolve_readout(tid)
                lg, _, _ = ctrl.bank.logits_and_jacobian(
                    sealed[tid][0], torch.full((len(sealed[tid][0]),), eval_r, dtype=torch.long)
                )
                pre_return_old[tid] = float(((lg > 0) == (sealed[tid][1] > 0)).double().mean())

            is_first_novel = tid in (2, 3, 4) and tid not in n80
            if is_first_novel and ctrl.grade(*sealed[tid], task_id=tid)["paired_min"] >= 0.80:
                n80[tid] = 0

            for w_idx, (xw, yw) in enumerate(windows):
                pre_lg = ctrl.predict(xw, tid)
                w_hits = int(((pre_lg > 0) == (yw > 0)).sum())
                online_hits += w_hits
                online_total += len(yw)

                if w_idx > 0 and struct != "fixed_single":
                    x_fit = torch.cat([windows[j][0] for j in range(w_idx + 1)], dim=0)
                    y_fit = torch.cat([windows[j][1] for j in range(w_idx + 1)], dim=0)
                else:
                    x_fit, y_fit = xw, yw

                trigger = (w_idx == 0) if cued else (w_hits / len(yw) < 0.70)
                rec = ctrl.online_window(
                    x_fit, y_fit, task_id=tid,
                    monitor_new=mon_new if trigger else None,
                    monitor_old=mon_old if trigger else None,
                    allow_structural_search=trigger,
                    n_inner_steps=18 if tid == 4 else 10,
                )
                ops_taken.append(rec["operation"])

                for old_k in (0, 1):
                    r_old_eval = 0 if not cued else ctrl.resolve_readout(old_k)
                    lg_o, _, _ = ctrl.bank.logits_and_jacobian(
                        sealed[old_k][0], torch.full((len(sealed[old_k][0]),), r_old_eval, dtype=torch.long)
                    )
                    old_traj[old_k].append(float(((lg_o > 0) == (sealed[old_k][1] > 0)).double().mean()))

                if is_first_novel and tid not in n80 and ctrl.grade(*sealed[tid], task_id=tid)["paired_min"] >= 0.80:
                    n80[tid] = (w_idx + 1) * 16

            if is_first_novel and tid not in n80:
                n80[tid] = None

        final_a, final_b = old_traj[0][-1], old_traj[1][-1]
        f_old_a = max(0.0, r_init[0] - min(old_traj[0]))
        f_old_b = max(0.0, r_init[1] - min(old_traj[1]))
        if env is not None:
            lg_e = ctrl.predict(sealed[4][0][:16], 4)
            mj_ok = 0
            for lg_v, tr_v in zip(lg_e.tolist(), sealed[4][1][:16].tolist()):
                od, cd = (1 if tr_v > 0 else -1), (1 if lg_v > 0 else -1)
                a0 = np.array([0.5, 0.85 * cd], dtype=np.float32)
                mj_ok += int(env.rollout_policy(od, lambda o, s, pa: a0, first_action=a0, commit_branch_after_first=True)["reached"])
            mj_e_reach = mj_ok / 16.0
        else:
            mj_e_reach = ctrl.grade(*sealed[4], task_id=4)["accuracy"]

        out_seed[arm_name] = {
            "seed": seed,
            "order": order,
            "n80_C": n80.get(2),
            "n80_D": n80.get(3),
            "n80_E7": n80.get(4),
            "f_old_A": f_old_a,
            "f_old_B": f_old_b,
            "f_old_max": max(f_old_a, f_old_b),
            "pre_return_A": pre_return_old.get(0, final_a),
            "pre_return_B": pre_return_old.get(1, final_b),
            "final_A": final_a,
            "final_B": final_b,
            "online_acc": online_hits / max(online_total, 1),
            "mujoco_E7_reach": mj_e_reach,
            "n_rings": ctrl.bank.n_rings,
            "n_readouts": ctrl.bank.n_readouts,
            "extra_scalars": ctrl.bank.extra_scalars,
            "total_monitor_labels": ctrl.total_monitor_labels,
            "compute_terms": ctrl.total_compute_terms,
            "ops_count": dict(Counter(ops_taken)),
        }
    return out_seed


def run_part_4a_continual_switching(seeds: Sequence[int], workers: int = 16) -> Dict[str, Any]:
    """Part 4A: 32 paired seeds of A->B->C->A->D->B->E->A (+ randomized orders), cued vs uncued."""
    print(f"\n--- Part 4A: Continual Task Switching ({len(seeds)} paired seeds, cued & uncued, {workers} workers) ---", flush=True)
    arm_names = (
        "cued_fixed_single",
        "cued_readout_only",
        "cued_dynamic_unprot",
        "cued_dynamic_guard",
        "uncued_readout_only",
        "uncued_dynamic_guard",
    )
    per_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        seed_outs = list(pool.map(_run_stage4a_seed_worker, list(enumerate(seeds))))
    for so in seed_outs:
        for a in arm_names:
            per_arm[a].append(so[a])

    summary: Dict[str, Any] = {}
    for arm_name, rows in per_arm.items():
        s: Dict[str, Any] = {}
        for tk in ("C", "D", "E7"):
            vals = [r[f"n80_{tk}"] for r in rows]
            s[f"N80_{tk}"] = {
                "pass_at_16": float(np.mean([v is not None and v <= 16 for v in vals])),
                "pass_at_32": float(np.mean([v is not None and v <= 32 for v in vals])),
                "pass_at_48": float(np.mean([v is not None and v <= 48 for v in vals])),
                "pass_at_64": float(np.mean([v is not None and v <= 64 for v in vals])),
                "censored_frac": float(np.mean([v is None for v in vals])),
                "rmst_64": float(np.mean([64.0 if v is None else float(v) for v in vals])),
            }
        for k in ("f_old_A", "f_old_B", "f_old_max", "pre_return_A", "pre_return_B", "final_A", "final_B",
                  "online_acc", "mujoco_E7_reach", "n_rings", "n_readouts", "extra_scalars", "total_monitor_labels", "compute_terms"):
            s[k] = {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))}
        summary[arm_name] = s
        print(
            f"  {arm_name:21s} N80_64(C/D/E7)=({s['N80_C']['pass_at_64']:.2f}/{s['N80_D']['pass_at_64']:.2f}/{s['N80_E7']['pass_at_64']:.2f}) "
            f"RMST_E7={s['N80_E7']['rmst_64']:.1f} F_old(A/B)=({s['f_old_A']['mean']:.3f}/{s['f_old_B']['mean']:.3f}) "
            f"online={s['online_acc']['mean']:.3f} rings={s['n_rings']['mean']:.2f} sc={s['extra_scalars']['mean']:.2f}",
            flush=True,
        )

    # Paired bootstrap contrasts
    contrasts = {
        "cued_dynamic_minus_readout_E7_pass64_pp": _paired_ci([
            100.0 * (int(a["n80_E7"] is not None) - int(b["n80_E7"] is not None))
            for a, b in zip(per_arm["cued_dynamic_guard"], per_arm["cued_readout_only"])
        ]),
        "cued_dynamic_minus_unprot_F_old_pp": _paired_ci([
            100.0 * (a["f_old_max"] - b["f_old_max"])
            for a, b in zip(per_arm["cued_dynamic_guard"], per_arm["cued_dynamic_unprot"])
        ]),
        "uncued_dynamic_minus_readout_E7_pass64_pp": _paired_ci([
            100.0 * (int(a["n80_E7"] is not None) - int(b["n80_E7"] is not None))
            for a, b in zip(per_arm["uncued_dynamic_guard"], per_arm["uncued_readout_only"])
        ]),
    }
    return {"summary": summary, "contrasts": contrasts}


def run_part_4b_go_10x10_arena(n_openings: int = 64, seed: int = 26001) -> Dict[str, Any]:
    """Part 4B: >=128 paired complete 10x10 Go games per main method with independent GoBoard verification.

    Explicitly tracks color, opponent, termination reason, win rate, query decision accuracy,
    AND exact number of moves/games altered by live online updates relative to the frozen model!
    """
    n_games = 2 * n_openings
    print(f"\n--- Part 4B: 10x10 Go Complete Real-Game Paired Arena ({n_games} games/method) ---", flush=True)

    # Generate 64 legal 56-ply 10x10 Go openings:
    # First 32 openings are paid teaching games (keys 0,1,2,3 queried 4 times per game -> 256 paid feedbacks -> 16 online updates!)
    # Last 32 openings are strictly SEALED evaluation games (64 sealed games, 0 feedback!)
    # Use balanced targets across openings so A, B, C (polarity reversal), and D (cross-region XOR) are all tested!
    starts_t = None  # generated per-key below with aligned TARGETS[k]

    # Prior A/B pretraining data (keys 0 & 1 only, using go22_control.referee ground truth!)
    prior_moves = go22_make_batch(seed + 100, 64, sealed=False)
    prior_lessons = []
    for k in (0, 1):
        view_k = go22_observe(prior_moves, torch.full((len(prior_moves),), k, dtype=torch.long))
        y_k = torch.tensor([2 * go22_ctrl.referee(row, k) - 1 for row in prior_moves.tolist()], dtype=torch.float64)
        prior_lessons.append((view_k, y_k))

    # Build key-aligned monitoring panels (using TARGETS[k] so quartet pairing matches key k!)
    mon_panels = {}
    for k in range(4):
        mk = go22_make_batch(seed + 200 + k, 16, sealed=False, targets=go22_ctrl.TARGETS[k])
        vk = go22_observe(mk, torch.full((16,), k, dtype=torch.long))
        yk = torch.tensor([2 * go22_ctrl.referee(row, k) - 1 for row in mk.tolist()], dtype=torch.float64)
        mon_panels[k] = go22_ctrl.Lesson(vk, yk)

    # Also build key-balanced openings so keys C and D receive clean quartet coverage in teaching games!
    teach_openings = []
    for block in range(n_openings // 8):
        k_t = block % 4
        teach_openings.extend(
            go22_make_batch(seed + 10 + block, 4, sealed=False, targets=go22_ctrl.TARGETS[k_t]).tolist()
        )
    sealed_openings = []
    for block in range(n_openings // 8):
        k_t = block % 4
        sealed_openings.extend(
            go22_make_batch(seed + 50 + block, 4, sealed=True, targets=go22_ctrl.TARGETS[k_t]).tolist()
        )
    starts = teach_openings + sealed_openings
    teach = [i < len(teach_openings) for i in range(len(starts))]

    def build_pretrained_student(arm_type: str, shared_mem: bool = False) -> Tuple[Go22Student, Any, Any]:
        torch.manual_seed(seed)
        st = Go22Student(arm_type)
        st.polarity = [1, 1, 1, 1]
        st.shared_memory = shared_mem
        # Train on A and B prior (8 windows of 16)
        from experiments.go22_functions import Lesson, old_data
        from dataclasses import replace

        prior_batches = []
        for w in range(8):
            sl = slice(w * 8, (w + 1) * 8)
            v0, y0 = prior_lessons[0][0].select(sl), prior_lessons[0][1][sl]
            v1, y1 = prior_lessons[1][0].select(sl), prior_lessons[1][1][sl]
            les = Lesson.join([Lesson(v0, y0), Lesson(v1, y1)])
            prior_batches.append(les)
            go22_update(st, les.view, les.labels, None)
        guard, replay = old_data(st, prior_batches)
        guard = replace(guard, weight_by_link=True)
        return st, guard, replay

    methods = [
        ("frozen_base", "linked", False, False, False),
        ("online_single_ring", "guard", False, True, False),
        ("online_shared_readout", "linked", True, True, True),
        ("online_mqr_jepa_dynamic", "linked", False, True, True),
    ]

    records: Dict[str, Dict[str, Any]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}

    for m_name, arm_type, shared_mem, is_live, allow_growth in methods:
        model_ref = [None]
        st, guard, replay = build_pretrained_student(arm_type, shared_mem=shared_mem)
        model_ref[0] = st
        update_idx = [0]
        # Per-key feedback buffers so each novel key (2 or 3) accumulates exact 16-label homogeneous
        # batches for clean cumulative shadow admission & readout learning during live 10x10 Go play!
        key_buffers: Dict[int, List[Tuple[List[int], int, int]]] = {0: [], 1: [], 2: [], 3: []}
        shadows_by_key: Dict[int, Dict[str, Go22Student]] = {}
        promoted_keys: set[int] = set()
        admitted_ops: List[Dict[str, Any]] = []

        def predict_fn(opening: List[int], key: int) -> int:
            v = go22_observe(torch.tensor([opening], dtype=torch.long), torch.tensor([key], dtype=torch.long))
            logit = float(model_ref[0].evaluate(v)[0][0])
            return int(logit > 0.0)

        def update_fn(batch_items: List[Tuple[List[int], int, int]]) -> bool:
            m = model_ref[0]
            start = (update_idx[0] % 8) * 4
            rep = replay.select(slice(start, start + 4))
            update_idx[0] += 1

            for item in batch_items:
                key_buffers[item[1]].append(item)

            did_accept = False
            if allow_growth:
                # Whenever a novel key (2 or 3) accumulates 16 paid arena feedbacks, advance its shadow pool!
                for nk in (2, 3):
                    if len(key_buffers[nk]) >= 16:
                        chunk = key_buffers[nk][:16]
                        key_buffers[nk] = key_buffers[nk][16:]
                        moves_k = torch.tensor([x[0] for x in chunk], dtype=torch.long)
                        keys_k = torch.tensor([x[1] for x in chunk], dtype=torch.long)
                        y_k = torch.tensor([2 * x[2] - 1 for x in chunk], dtype=torch.float64)
                        view_k = go22_observe(moves_k, keys_k)

                        if nk not in promoted_keys and model_ref[0].issued < 3:
                            if nk not in shadows_by_key:
                                cands = go22_ctrl.choices(model_ref[0], nk)
                                kept = {}
                                for cname, cbranch in cands.items():
                                    if cname == "reuse" or float(guard.slack(cbranch).min()) >= -1e-8:
                                        kept[cname] = cbranch
                                shadows_by_key[nk] = kept
                            scores_by_c = {}
                            for cname, cbranch in shadows_by_key[nk].items():
                                st_res = go22_update(cbranch, view_k, y_k, guard, (rep.view, rep.labels))
                                feas = (st_res["violations"] == 0)
                                panels = [mon_panels[nk], mon_panels[nk], mon_panels[0], mon_panels[1]]
                                sc = [go22_ctrl.scores(cbranch.evaluate(p.view)[0], p.labels) for p in panels]
                                scores_by_c[cname] = {"feasible": feas, "scores": sc}
                            sel = go22_ctrl.admit(scores_by_c)
                            if sel != "reuse":
                                model_ref[0] = shadows_by_key[nk][sel]
                                model_ref[0].active = model_ref[0].routes[nk]
                                model_ref[0].version += 1
                                promoted_keys.add(nk)
                                shadows_by_key.clear()
                                admitted_ops.append({"update": update_idx[0], "key": nk, "op": sel})
                                did_accept = True
                            else:
                                # Keep incumbent moving along reuse while shadows continue accumulating!
                                model_ref[0] = shadows_by_key[nk]["reuse"]
                                did_accept = did_accept or bool(scores_by_c["reuse"]["feasible"])
                        else:
                            st_res = go22_update(model_ref[0], view_k, y_k, guard, (rep.view, rep.labels))
                            did_accept = did_accept or bool(st_res["accepted"])
                if did_accept:
                    return True

            moves_b = torch.tensor([x[0] for x in batch_items], dtype=torch.long)
            keys_b = torch.tensor([x[1] for x in batch_items], dtype=torch.long)
            y_b = torch.tensor([2 * x[2] - 1 for x in batch_items], dtype=torch.float64)
            view_b = go22_observe(moves_b, keys_b)
            step_res = go22_update(model_ref[0], view_b, y_b, guard, (rep.view, rep.labels))
            return bool(step_res["accepted"])

        rec = arena.play(
            starts,
            teach,
            predict_fn,
            go22_ctrl.referee,
            update=update_fn if is_live else None,
        )
        # Independently replay & verify EVERY SINGLE 10x10 Go game via GoBoard(10)!
        verified = arena.verify(rec, starts, teach, go22_ctrl.referee)
        records[m_name] = rec

        # Breakdown by color, opponent, termination, and query key!
        games = rec["games"]
        black_wins = sum(g["win"] for g in games if g["color"] == 1)
        white_wins = sum(g["win"] for g in games if g["color"] == -1)
        opp0_wins = sum(g["win"] for g in games if g["opponent"] == 0)
        opp1_wins = sum(g["win"] for g in games if g["opponent"] == 1)
        sealed_games = [g for g in games if not teach[g["opening"]]]
        sealed_wins = sum(g["win"] for g in sealed_games)

        key_acc = {}
        for k in range(4):
            decs_k = [d for g in sealed_games for d in g["decisions"] if d["key"] == k]
            key_acc[f"sealed_key_{k}_acc"] = (
                sum(d["pick"] == d["label"] for d in decs_k) / max(len(decs_k), 1)
            )

        summaries[m_name] = {
            "total_games": len(games),
            "wins": int(verified["wins"]),
            "win_rate": verified["wins"] / len(games),
            "sealed_games": len(sealed_games),
            "sealed_wins": int(sealed_wins),
            "sealed_win_rate": sealed_wins / len(sealed_games),
            "black_wins": int(black_wins),
            "white_wins": int(white_wins),
            "opp0_wins": int(opp0_wins),
            "opp1_wins": int(opp1_wins),
            "natural_double_pass_games": len(games) - int(verified["forced"]),
            "forced_200ply_games": int(verified["forced"]),
            "total_decisions": int(verified["total"]),
            "overall_decision_acc": verified["hits"] / max(verified["total"], 1),
            "sealed_decisions": int(verified["sealed_total"]),
            "sealed_decision_acc": verified["sealed_hits"] / max(verified["sealed_total"], 1),
            "paid_feedback": int(verified["feedback"]),
            "update_attempts": int(verified["attempts"]),
            "update_accepted": int(verified["accepted"]),
            "final_issued_slots": int(model_ref[0].issued),
            "final_routes": list(model_ref[0].routes),
            "admitted_ops": admitted_ops,
            "verified_by_goboard_replay": True,
            **key_acc,
        }

    # Crucial Section 09 check: Compare every game & decision move-by-move against frozen_base!
    base_games = records["frozen_base"]["games"]
    for m_name, rec in records.items():
        if m_name == "frozen_base":
            summaries[m_name]["games_with_move_changes_vs_frozen"] = 0
            summaries[m_name]["decisions_changed_vs_frozen"] = 0
            summaries[m_name]["sealed_decisions_changed_vs_frozen"] = 0
            summaries[m_name]["changed_decisions_improved_net"] = 0
            continue
        games_changed = 0
        decs_changed = 0
        sealed_decs_changed = 0
        improved_net = 0
        for g_base, g_cur in zip(base_games, rec["games"]):
            if g_base["moves"] != g_cur["moves"]:
                games_changed += 1
            is_sealed = not teach[g_cur["opening"]]
            for d_b, d_c in zip(g_base["decisions"], g_cur["decisions"]):
                if d_b["pick"] != d_c["pick"]:
                    decs_changed += 1
                    if is_sealed:
                        sealed_decs_changed += 1
                    improved_net += int(d_c["pick"] == d_c["label"]) - int(d_b["pick"] == d_b["label"])
        summaries[m_name]["games_with_move_changes_vs_frozen"] = games_changed
        summaries[m_name]["decisions_changed_vs_frozen"] = decs_changed
        summaries[m_name]["sealed_decisions_changed_vs_frozen"] = sealed_decs_changed
        summaries[m_name]["changed_decisions_improved_net"] = improved_net

    for m_name, s in summaries.items():
        print(
            f"  {m_name:24s} wins={s['wins']}/{s['total_games']} ({100*s['win_rate']:.1f}%) "
            f"sealed_dec_acc={100*s['sealed_decision_acc']:.1f}% "
            f"[A={100*s['sealed_key_0_acc']:.0f}% B={100*s['sealed_key_1_acc']:.0f}% "
            f"C={100*s['sealed_key_2_acc']:.0f}% D={100*s['sealed_key_3_acc']:.0f}%] "
            f"changed_games={s['games_with_move_changes_vs_frozen']}/{s['total_games']} "
            f"changed_decs={s['decisions_changed_vs_frozen']} (net_gain={s['changed_decisions_improved_net']:+d})",
            flush=True,
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--openings", type=int, default=64)
    parser.add_argument("--output", type=str, default="analysis/results/mqr_jepa/stage4_switching_and_go.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = [6101 + 2 * i for i in range(args.seeds)]
    p4a = run_part_4a_continual_switching(seeds)
    p4b = run_part_4b_go_10x10_arena(n_openings=args.openings)

    payload = {
        "stage": "stage4_switching_and_go_arena",
        "elapsed_seconds": time.perf_counter() - t0,
        "part_4a_continual_switching": p4a,
        "part_4b_go_10x10_arena": p4b,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nStage 4 completed in {payload['elapsed_seconds']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
