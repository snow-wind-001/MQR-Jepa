"""Reconstruct released INTACT E1 starts and audit paired Direct evaluation.

The statistical unit for model replication is a training seed. Each training
seed is averaged over tasks and evaluation draws with equal weights. Starts
and even entire episodes may recur across draws or fitted policies.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "UsedCode/JEPA/INTACT-JEPA"
REVISION = "69f8a2e96c00417a1df1b321e736d2e2634ebe30"
TASKS = {"tworoom": "tworoom", "pusht": "pusht_expert_train", "reacher": "reacher",
         "cube": "ogbench/cube_single_expert"}
TRAIN = (0, 42, 3072)
EVAL = (0, 1, 42)


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return sha256(f"{a.dtype.str}:{a.shape}:".encode() + a.tobytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def starts_from_rows(episodes: np.ndarray, steps: np.ndarray, seed: int) -> list[list[int]]:
    """Match upstream's row sampling exactly, including the exclusive upper bound."""
    last = np.full(int(np.max(episodes)) + 1, -1, dtype=np.int64)
    np.maximum.at(last, episodes, steps)
    rows = np.flatnonzero(steps + 25 <= last[episodes])
    chosen = np.random.default_rng(seed).choice(len(rows) - 1, size=100, replace=False)
    return [[int(episodes[i]), int(steps[i])] for i in sorted(rows[chosen])]


def dev_starts(episodes: list[int], lengths: np.ndarray, n: int, seed: int) -> list[list[int]]:
    g = np.random.default_rng(seed)
    eligible = [e for e in episodes if lengths[e] > 25]
    sampled = g.choice(eligible, size=n, replace=False)
    return sorted([int(e), int(g.integers(lengths[e] - 25))] for e in sampled)


def source_facts(home: Path, task: str, split: str, n: int, seeds: list[int]) -> dict:
    """Rebuild action histories and normalizer on the relevant rows of the HDF5 file."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    with h5py.File(home / "datasets" / (TASKS[task] + ".h5"), "r") as f:
        episodes = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].ravel().astype(np.int64)
        steps = f["step_idx"][:].ravel().astype(np.int64)
        lengths, offsets = (f[k][:].ravel().astype(np.int64) for k in ("ep_len", "ep_offset"))
        actions = f["action"][:]
    starts = {s: starts_from_rows(episodes, steps, s) for s in EVAL}
    manifest_hash = None
    data = actions
    if split == "dev":
        reserved = sorted({e for pairs in starts.values() for e, _ in pairs})
        pool = sorted(set(np.flatnonzero(lengths > 25)) - set(reserved))
        dev_count = max(n, min(400, len(pool) // 4))
        dev = sorted(np.random.default_rng(51211).choice(pool, dev_count, replace=False).tolist())
        train = sorted(set(range(len(lengths))) - set(reserved) - set(dev))
        path = home / "cache" / f"dev-v2-{task}-{dev_count}.json"
        manifest_hash = sha256(path.read_bytes()).hexdigest()
        manifest = read(path)
        check(manifest["splits"] == {"train": train, "val": reserved, "test": dev},
              "Development statistics leaked evaluation episodes")
        check(manifest["episode_lengths_sha256"] == sha256(lengths.tobytes()).hexdigest(),
              "Mismatched episode lengths")
        starts = {s: dev_starts(dev, lengths, n, s) for s in seeds}
        data = actions[np.isin(episodes, train)]
    else:
        check(n == 100 and set(seeds) <= set(EVAL), "Unexpected official draw")
    stats = StandardScaler().fit(data[~np.isnan(data).any(axis=1)])
    result = {}
    for seed in seeds:
        history = np.zeros((n, 5, actions.shape[-1]), dtype=np.float32)
        for i, (episode, t) in enumerate(starts[seed]):
            end = offsets[episode] + t
            if t > 0:
                k = min(t, 5)
                history[i, -k:] = np.nan_to_num(actions[end-k:end], nan=0.)
        result[seed] = {
            "starts": starts[seed], "manifest_sha256": manifest_hash,
            "initial_history_sha256": digest(history),
            "action_statistics_sha256": digest(np.stack([stats.mean_, stats.scale_])),
        }
    return result


def executed(r: dict) -> np.ndarray:
    """Decode commands sent to env.step, prior to any environment-specific clipping."""
    t = r["trace"]
    blob = t["executed"]
    shape = (t["primitive_steps"], r["n_eval"], 5 if r["task"] == "cube" else 2)
    check(tuple(blob["shape"]) == shape and blob["dtype"] in ("<f4", "<f8"), "Action shape or type")
    data = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    a = np.frombuffer(data, dtype=blob["dtype"]).reshape(shape)
    if "sha256" in blob:
        check(blob["sha256"] == digest(a), "Motor command shape or type drift")
    check(sha256(data).hexdigest() == t["all_actions_sha256"] and
          sha256(a[:25].tobytes()).hexdigest() == t["first_plan_executed_sha256"], "Action digest mismatch")
    live = np.arange(len(a))[:, None] < np.array(t["live_steps"])[None, :]
    check(np.isfinite(a[live]).all() and np.isnan(a[~live]).all(), "Dead or live actions inconsistent")
    return a


def applied(r: dict) -> np.ndarray:
    """Check inputs inside the command-history wrapper against a separate perturbation calculation."""
    t = r["trace"]
    sent = executed(r)
    kind = r.get("actuator", "nominal")
    if kind == "nominal":
        check("applied" not in t, "Unexpected actuator wrapper on nominal trials")
        return sent
    check(r["split"] == "dev" and r["task"] in ("tworoom", "pusht")
          and kind in ("cw20", "ccw20", "gain075", "lag1", "cw12", "ccw12", "cw32", "ccw32"),
          "Invalid actuator experiment")
    blob = t["applied"]
    check(tuple(blob["shape"]) == sent.shape and blob["dtype"] == "<f4", "Applied action shape")
    buf = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    actual = np.frombuffer(buf, dtype=np.float32).reshape(sent.shape)
    check(digest(actual) == blob["sha256"], "Applied action digest mismatch")
    u = sent.astype(np.float32)
    if kind == "lag1":
        expected = np.roll(u, 1, axis=0)
        expected[0] = 0.
        expected[np.isnan(u)] = np.nan
    elif kind == "gain075":
        expected = u * .75
    else:
        angle = (1 if kind.startswith("ccw") else -1) * int(kind[-2:]) * np.pi / 180
        xy = u[..., 0].astype(np.float64) + 1j * u[..., 1].astype(np.float64)
        xy *= np.exp(1j * angle)
        expected = np.stack((xy.real, xy.imag), axis=-1).astype(np.float32)
    check(np.allclose(expected, actual, equal_nan=True, rtol=1e-6, atol=1e-7),
          "Command history differs from the applied trajectory")
    return actual


def two_room_effective(r: dict) -> tuple[np.ndarray, int]:
    """Replicate the float32 component clamp inside SWM TwoRoom.step, before collision handling."""
    check(r["task"] == "tworoom", "Only TwoRoom has this audited command convention")
    sent = applied(r).astype(np.float32)
    return np.clip(sent, -1., 1.), int((np.abs(sent) > 1.).any(axis=2).sum())


def check_cell(r: dict) -> None:
    n, mode, t = r["n_eval"], r["mode"], r["trace"]
    check(r["split"] in ("official", "dev") and n > 0, "Evaluation split")
    if r["split"] == "official":
        check(n == 100 and r["eval_seed"] in EVAL and r["statistics"] == "upstream_all"
              and r["manifest_sha256"] is None, "Official split or statistics")
    else:
        check(r["eval_seed"] not in EVAL and r["statistics"] == "exclude_dev_and_reserved"
              and r["manifest_sha256"] is not None, "Development split or statistics")
    check(r["task"] in TASKS and r["train_seed"] in TRAIN, "Unknown E1 task or training seed")
    check(r["reference_commit"] == REVISION, "Not the released reference revision")
    check(r["sdpa"]["effective_policy"] == "math_only", "Unexpected SDPA mode")
    check(r["action_history"]["slots"] == 5 and r["action_history"]["mode"] == "expert_continuation"
          and not r["action_history"]["target_action_visible"]
          and not r["action_history"]["current_dataset_row_action_used"], "History protocol")
    check(r["contract"]["solver_target"] == "direct_solver.DirectSolver"
          and r["contract"]["search_initialization"] == "none-zero-search", "Expected Direct")
    check([r[k] for k in ("H", "RH", "action_block", "goal_offset", "primitive_budget")]
          == [5, 5, 5, 25, 50], "Changed control budget")
    cfg = r["evaluation_config"]
    check(cfg["eval"]["num_eval"] == n == cfg["world"]["num_envs"]
          and cfg["seed"] == r["eval_seed"] and cfg["policy"] == r["checkpoint"]["policy_id"]
          and cfg["eval"]["dataset_name"] == TASKS[r["task"]]
          and cfg["eval"]["eval_budget"] == 50 and cfg["eval"]["goal_offset_steps"] == 25
          and cfg["plan_config"] == {"horizon": 5, "receding_horizon": 5, "action_block": 5},
          "Evaluation configuration mismatch")
    outcomes = r["episode_successes"]
    check(len(outcomes) == n and set(outcomes) <= {0, 1} and sum(outcomes) == r["successes"]
          and len(r["starts"]) == n == len({tuple(x) for x in r["starts"]}), "Outcome denominator")
    steps, calls = t["primitive_steps"], t["solver_calls"]
    check(1 <= steps <= 50 and len(calls) == (steps + 24) // 25, "Unexpected replan count")
    check(len(t["live_steps"]) == n and all(1 <= x <= steps for x in t["live_steps"])
          and all(s or l == 50 for s, l in zip(outcomes, t["live_steps"])), "Inconsistent wait mode")
    applied(r)
    timing = r["solver_timing"]
    check(timing["num_solves"] == len(calls) and timing["forward_calls_sum"] == 5 * len(calls)
          and all(timing[k + "_sum"] == 0 for k in (
              "get_cost_calls", "candidate_action_sequences", "candidate_action_steps",
              "configured_candidate_sequences_per_solve", "final_mean_rescored_sequences"
          )), "Extra search or forward calls")
    check((r["adapter"] is None) == (mode == "direct"), "Adapter identity")
    if mode != "direct":
        check(len(t["plans"]) == len(calls) and mode == r["adapter"]["mode"], "Adapter trace")
    if r.get("frame_sha256"):
        check(len(t["module_inputs"]) == len(calls), "Missing module input logs")
        check(len(r["frame_sha256"]) == len(r["world_sha256"]) == 64
              and 1 <= r["simulation_workers"] <= 16, "Missing world or frame provenance")
        for call, work in zip(calls, t["module_inputs"]):
            batch = len(call["slots"])
            check(set(work) == {"encoder", "predictor", "intent_actor", "action_encoder"}
                  and list(map(len, (work["encoder"], work["predictor"], work["intent_actor"],
                                     work["action_encoder"]))) == [2, 5, 5, 11],
                  "Planner made extra or missing calls")
            check(all(d[0] == batch for shapes in work.values() for d in shapes)
                  and [s[1] for s in work["predictor"]] == [1, 2, 3, 3, 3],
                  "Hidden candidates or altered context length")
    for j, call in enumerate(calls):
        slots = [i for i, l in enumerate(t["live_steps"]) if l > j * 25]
        check(call["slots"] == slots and call["step"] == j * 25
              and len(call["per_slot_sha256"]) == len(slots)
              and set(call["inputs"]) == {"pixels", "goal", "action"}, "Solver slots or inputs")
        if mode == "direct":
            continue
        plan = t["plans"][j]
        uses_real_error = mode not in ("identity", "frame_no_feedback", "frame_stateless")
        expected = len(slots) if j and uses_real_error and r["adapter"]["gain"] > 0 else 0
        check(plan["online_updates"] == expected and 0 <= plan["nonzero_updates"] <= expected
              and plan["forward_calls"] == 5 and plan["slots"] == slots and plan["batch"] == len(slots),
              "Online update before actual observation or wrong batch")
        if mode.startswith("frame_"):
            check(bool(r.get("frame_sha256")) and plan["frame_axes"] == (3 if r["task"] == "cube" else 2),
                  "Frame adapter or axes missing")
            check(plan["frame_writer_bytes"] >= plan["frame_state_bytes"] > 0
                  and (j or plan["unmodified_plan_sha256"] == call["plan_sha256"]),
                  "Frame memory or first plan mismatch")
            if mode not in ("frame_sum", "frame_ema", "frame_last"):
                check(0. <= plan["max_gram_error"] < 1e-5, "Frame lost isometry")
            if j:
                changes = np.asarray(plan["frame_correction"])
                magnitudes = np.linalg.norm(changes, axis=1)
                check(changes.shape == (len(slots), plan["frame_axes"])
                      and np.isfinite(changes).all()
                      and (magnitudes <= r["adapter"]["max_relative"]+1e-6).all()
                      and int((magnitudes > 0).sum()) == plan["corrected_plans"]
                      and int(((magnitudes > 0) & (np.asarray(plan["secant_coefficient"]) != 0)).sum())
                      == plan["nonzero_updates"], "Incorrect command feedback")
        if mode.startswith("transport_"):
            check(bool(r.get("transport_sha256")) and plan["transport_axes"] == (3 if r["task"] == "cube" else 2),
                  "Transport code or actuator coordinates missing")
            check(plan["motion_writer_bytes"] > 0 and plan["transport_state_bytes"] > 0
                  and (j or plan["unmodified_plan_sha256"] == call["plan_sha256"]),
                  "Transport altered first plan")
            if mode != "transport_sum":
                check(0. <= plan["max_path_norm2_error"] < 1e-5, "Joint rotation drift")
            if j:
                check(len(plan["accepted"]) == len(slots) == len(plan["rotation_angle"])
                      and 0 <= plan["max_raw_norm_error"] < 1e-4, "Primitive rotation or coverage")
        if j:
            check(0 <= plan["max_previous_action_error"] <= 1e-4, "Executed actions mismatch")
            if mode in ("path_ring", "path_swap"):
                check(0. <= plan["max_path_norm2_error"] < 1e-5, "Orthogonal path drift")


def paired(base: dict, candidate: dict) -> dict:
    """Count rescues and harms over the identical start set, including early successes."""
    for key in ("split", "train_seed", "eval_seed", "task", "starts", "n_eval", "sdpa",
                "versions", "torch", "checkpoint", "runtime_source_sha256", "physical_gpu_uuid",
                "action_history", "manifest_sha256", "environment_seeds", "evaluation_config",
                "script_sha256", "adapter_sha256", "contract", "statistics"):
        check(base[key] == candidate[key], "Unpaired " + key)
    check(base.get("motor_sha256") == candidate.get("motor_sha256"), "Motor source changed")
    check(base.get("transport_sha256") == candidate.get("transport_sha256"), "Transport source changed")
    for key in ("frame_sha256", "world_sha256", "simulation_workers"):
        check(base.get(key) == candidate.get(key), "Unpaired " + key)
    check(base.get("render_environment") == candidate.get("render_environment"), "Different renderer settings")
    check(base.get("actuator", "nominal") == candidate.get("actuator", "nominal"),
          "Unpaired actuator")
    a, b = base["trace"], candidate["trace"]
    check(a.get("module_inputs") == b.get("module_inputs"), "Different physical model call sizes")
    for k in ("initial_history_sha256", "action_statistics_sha256", "first_plan_executed_sha256"):
        check(a[k] == b[k], "Unpaired " + k)
    ca, cb = a["solver_calls"], b["solver_calls"]
    check(len(ca) == len(cb) and ca[0] == cb[0], "First plan changed")
    if base["mode"] == "direct" and candidate["mode"].startswith(("transport_", "frame_")):
        check([p["unmodified_plan_sha256"] for p in b["plans"]] == [p["plan_sha256"] for p in ca],
              "Transport did not use the original Direct plans")
    check([min(x, 25) for x in a["live_steps"]] == [min(x, 25) for x in b["live_steps"]],
          "First intervention occurred too early")
    slots, changed = [], []
    if len(ca) > 1:
        slots = ca[1]["slots"]
        check(slots == cb[1]["slots"] and ca[1]["inputs"] == cb[1]["inputs"], "Second plan input changed")
        changed = [i for i, x, y in zip(slots, ca[1]["per_slot_sha256"], cb[1]["per_slot_sha256"]) if x != y]
    x = np.asarray(base["episode_successes"], dtype=int)
    y = np.asarray(candidate["episode_successes"], dtype=int)
    count = min(a["primitive_steps"], b["primitive_steps"])
    both = np.arange(count)[:, None] < np.minimum(a["live_steps"], b["live_steps"])[None, :]
    diff = (executed(base)[:count] != executed(candidate)[:count]).any(-1) & both
    acted = set(np.flatnonzero(diff.any(0)))
    check(not diff[:25].any() and acted <= set(changed), "Change outside replanned controls")
    check(set(np.flatnonzero(y != x)) <= acted, "Different outcome without action change")
    check(set(np.flatnonzero(np.not_equal(a["live_steps"], b["live_steps"]))) <= acted,
          "Different termination without action change")
    effective = {}
    if base["task"] == "tworoom":
        real_x, clips_x = two_room_effective(base)
        real_y, clips_y = two_room_effective(candidate)
        different = ((real_x[:count] != real_y[:count]).any(-1) & both).any(0)
        changed_outcome = (x != y) | np.not_equal(a["live_steps"], b["live_steps"])
        check(not (changed_outcome & ~different).any(), "TwoRoom outcome changed without effective control")
        effective = {"effective_changed_after_clamp": int(different.sum()),
                     "direct_clipped_steps": clips_x, "adapted_clipped_steps": clips_y,
                     "direct_live_steps": sum(a["live_steps"]), "adapted_live_steps": sum(b["live_steps"])}
    elif base.get("actuator", "nominal") != "nominal":
        different = ((applied(base)[:count] != applied(candidate)[:count]).any(-1) & both).any(0)
        check(not (((x != y) | np.not_equal(a["live_steps"], b["live_steps"])) & ~different).any(),
              "Outcome changed without changing the applied trajectory")
        effective = {"applied_trajectory_changed": int(different.sum())}
    if candidate["mode"] == "identity" or not candidate["adapter"]["gain"]:
        check(a["all_actions_sha256"] == b["all_actions_sha256"] and ca == cb
              and a["live_steps"] == b["live_steps"] and np.array_equal(x, y), "Identity changed policy")
    return {
        "direct": int(x.sum()), "adapted": int(y.sum()), "denominator": len(x),
        "rescued": int(sum(y > x)), "harmed": int(sum(y < x)),
        "both_success": int(sum((x + y) == 2)), "both_failed": int(sum((x + y) == 0)),
        "replanned": len(slots), "changed_plans": len(changed),
        "changed_executed": len(acted),
        "nonzero_updates": sum(v["nonzero_updates"] for v in b["plans"]),
        "delta": float((y - x).mean()), "delta_replanned": float((y - x)[slots].mean()) if slots else None,
        **effective,
    }


def summarize(pairs: list[tuple[dict, dict]]) -> dict:
    """Summarize a balanced rectangular panel. Do not pool repeatedly evaluated starts as i.i.d."""
    tasks, train, draws = (sorted({r[key] for r, _ in pairs}) for key in ("task", "train_seed", "eval_seed"))
    check(len(pairs) == len(tasks) * len(train) * len(draws), "Incomplete rectangular panel")
    cells = {}
    episodes, unique_starts = defaultdict(list), set()
    by_train, by_task = defaultdict(list), defaultdict(list)
    for base, other in pairs:
        task, seed, ev = base["task"], base["train_seed"], base["eval_seed"]
        k = f"{task}-s{seed}-e{ev}"
        check(k not in cells, "Duplicate E1 cell")
        row = cells[k] = paired(base, other)
        by_train[seed].append(row["delta"])
        by_task[task].append(row["delta"])
        for (ep, step), a, b in zip(base["starts"], base["episode_successes"], other["episode_successes"]):
            episodes[task, ep].append(b - a)
            unique_starts.add((task, ep, step))
    d = np.array([np.mean(by_train[s]) for s in train])
    # Conditional sensitivity only, given these trained weights.
    episode_weighted = {t: float(np.mean([np.mean(v) for k, v in episodes.items() if k[0] == t])) for t in tasks}
    raw = list(cells.values())
    rate = lambda k: float(np.mean([r[k] / r["denominator"] for r in raw]))
    summary = {
        "cells": cells, "direct": rate("direct"), "adapted": rate("adapted"), "delta": float(d.mean()),
        "unique_episode_count": len(episodes), "unique_start_count": len(unique_starts),
        "task_delta": {t: float(np.mean(v)) for t, v in by_task.items()},
        "task_episode_weighted_delta": episode_weighted,
        "train_seed_delta": {str(s): float(v) for s, v in zip(train, d)},
        "train_seed_sample_sd": float(d.std(ddof=1)) if len(train) > 1 else None,
        "counts": {k: sum(r[k] for r in raw) for k in (
            "direct", "adapted", "denominator", "rescued", "harmed", "both_success", "both_failed",
            "replanned", "changed_plans", "changed_executed", "nonzero_updates"
        )},
    }
    if len(train) == 3:
        signs = np.asarray(list(product((-1, 1), repeat=3)))
        summary["sign_flip_p_two"] = float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))
    return summary


def audit(folder: Path, home: Path | None = None) -> dict:
    """Audit raw records only by default. Supply home to check against the full original inputs."""
    rows, digests = defaultdict(dict), {}
    for path in sorted(folder.glob("*-s*-e*-*.json")):
        r = read(path)
        check_cell(r)
        key = (r["task"], r["train_seed"], r["eval_seed"])
        check(r["mode"] not in rows[key], "Duplicate cell/mode")
        rows[key][r["mode"]] = r
        digests[path.name] = sha256(path.read_bytes()).hexdigest()
    check(bool(rows), "Empty E1 results")
    baseline = next(iter(rows.values()))
    modes = sorted(baseline)
    check(set(modes) >= {"direct", "identity"}, "Missing Direct or identity")
    for cells in rows.values():
        check(modes == sorted(cells), "Unbalanced mode set")
        for mode, r in cells.items():
            for key in ("frame_sha256", "world_sha256"):
                check(r.get(key) == baseline["direct"].get(key), "Mixed versions for " + key)
            check(r.get("transport_sha256") == baseline["direct"].get("transport_sha256"),
                  "Mixed transport versions")
            for k in ("split", "actuator", "versions", "torch", "render_environment", "script_sha256",
                      "adapter_sha256", "motor_sha256",
                      "reference_commit", "n_eval", "runtime_source_sha256", "adapter", "physical_gpu_uuid"):
                check(r[k] == baseline[mode][k], f"Mixed runs or adapter settings in {k}")
    split, n = baseline["direct"]["split"], baseline["direct"]["n_eval"]
    tasks, train, draws = [sorted({k[i] for k in rows}) for i in range(3)]
    check(set(rows) == set(product(tasks, train, draws)), "Missing E1 cells")
    for task in tasks:
        workers = {v["direct"].get("simulation_workers", 1) for (t, _, _), v in rows.items() if t == task}
        check(len(workers) == 1 and (workers == {1} or task == "cube"), "Simulation scheduler drift")
    if home:
        facts = {t: source_facts(home, t, split, n, draws) for t in tasks}
        manifest = read(home / "meta/e1_MANIFEST.json")
        shards = {(r["task"], h["seed"]): r for h in manifest["training_seeds"] for r in h["shards"]}
        with (home / "meta/e1_RESULTS.csv").open() as f:
            published = {(r["task"], int(r["train_seed"]), int(r["eval_seed"])): int(r["successes"])
                         for r in csv.DictReader(f)}
        for t, s in product(tasks, train):
            shard = shards[t, s]
            path = home / shard["path"]
            check(sha256(path.read_bytes()).hexdigest() == shard["sha256"], "Wrong checkpoint file")
            cfg = sha256((path.parent / "config.json").read_bytes()).hexdigest()
            for e in draws:
                r = rows[t, s, e]["direct"]
                for k, v in facts[t][e].items():
                    check((r if k in r else r["trace"])[k] == v, f"Source mismatch in {k}")
                check(r["checkpoint"]["sha256"] == shard["sha256"]
                      and r["checkpoint"]["config_sha256"] == cfg
                      and r["checkpoint"]["state_dict_load"] == "strict", "Checkpoint mismatch")
                check(r["packaged_direct_successes"] == (published[t, s, e] if split == "official" else None),
                      "Packaged reference mismatch")
        for name, h in baseline["direct"]["runtime_source_sha256"].items():
            check(sha256((REFERENCE / name).read_bytes()).hexdigest() == h, "Upstream source mismatch")
        sources = {"script": "experiments/mqr_jepa_intact_eval.py", "adapter": "mqr/jepa/intact_ring.py",
                   "motor": "mqr/jepa/intact_motor.py"}
        if baseline["direct"].get("transport_sha256"):
            sources["transport"] = "mqr/jepa/intact_transport.py"
        if baseline["direct"].get("frame_sha256"):
            sources["frame"] = "mqr/jepa/intact_frame.py"
            sources["world"] = "experiments/mqr_jepa_intact_world.py"
        for key, name in sources.items():
            path = ROOT / name
            expected = baseline["direct"][key + "_sha256"]
            if split == "dev" and key == "script" and "frame" not in sources:
                # Verify early development pilots with their exact archived
                # script. Never permit alternate sources for official testing.
                version = "e1-v2" if "transport" in sources else "e1-v1"
                old = home / "source" / version / path.name
                if old.is_file():
                    path = old
            check(sha256(path.read_bytes()).hexdigest() == expected, f"Evaluation source mismatch: {path}")
    checks = {mode: summarize([(d["direct"], d[mode]) for d in rows.values()]) for mode in modes if mode != "direct"}
    return {
        "split": split, "actuator": baseline["direct"]["actuator"], "tasks": tasks,
        "train_seeds": train, "eval_seeds": draws, "n_eval": n,
        "full_released_design": (split == "official" and set(tasks) == set(TASKS)
                                 and tuple(train) == TRAIN and tuple(draws) == EVAL),
        "n_cells": len(rows), "file_sha256": digests, "comparisons": checks,
        "direct_minus_packaged_counts": {
            f"{t}-s{s}-e{e}": cell["direct"]["successes"] - cell["direct"]["packaged_direct_successes"]
            for (t, s, e), cell in rows.items() if split == "official"
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path, help="Optionally verify against original datasets and weights")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = audit(args.folder, args.home)
    path = args.folder / "summary.json"
    if args.verify or path.exists():
        check(read(path) == result, f"Stored summary differs from {path}")
    else:
        path.write_text(json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n")
    print("Checked", result["n_cells"], result["split"], "cells, complete E1:", result["full_released_design"])
    for key, values in result["comparisons"].items():
        print(key, values["counts"], "delta", round(values["delta"], 5), values["train_seed_delta"])


if __name__ == "__main__":
    main()
