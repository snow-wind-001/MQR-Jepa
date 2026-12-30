"""Reconstruct control effects, information barriers and recalls in the development stream."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, applied, check, digest, executed, read, starts_from_rows
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_transport import plan, reconstruct
from experiments import mqr_jepa_intact_stream as stream
from experiments.mqr_jepa_intact_eval import sha256_file, write_json
from mqr.jepa.intact_stream import HeadingConfig, HeadingMemory, query_heading


def array(blob: dict) -> np.ndarray:
    buf = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    x = np.frombuffer(buf, dtype=blob["dtype"]).reshape(blob["shape"])
    check(x.dtype == np.float32 and np.isfinite(x).all() and digest(x) == blob["sha256"],
          "Invalid recorded array")
    return x


def verify_dataset(source: dict, home: Path) -> None:
    """Independently reconstruct held-out episode IDs, action scale, starts and initial histories."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    task = source["task"]
    with h5py.File(home/"datasets"/(TASKS[task]+".h5"), "r") as f:
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].reshape(-1).astype(int)
        step = f["step_idx"][:].reshape(-1).astype(int)
        lens = f["ep_len"][:].reshape(-1).astype(int)
        starts = f["ep_offset"][:].reshape(-1).astype(int)
        u = f["action"][:]
    reserved = {e for seed in (0, 1, 42) for e, _ in starts_from_rows(ep, step, seed)}
    candidates = sorted(set(np.flatnonzero(lens>25)) - reserved)
    size = max(100, min(400, len(candidates)//4))
    prior_dev = set(np.random.default_rng(51211).choice(candidates, size, replace=False))
    eligible = sorted(set(candidates)-prior_dev)
    rng = np.random.default_rng(631183)
    draws = rng.choice(eligible, 672+96, replace=False)
    trial_pairs = [[int(i), int(rng.integers(lens[i]-25))] for i in draws]
    expected = trial_pairs[672:] if source["smoke"] else trial_pairs[:672]
    training = np.array(sorted(set(range(len(lens))) - reserved - prior_dev - set(draws)), dtype=np.int64)
    check(digest(training) == source["statistics_episodes"], "Wrong statistics split")
    values = u[np.isin(ep, training)]
    scaler = StandardScaler().fit(values[~np.isnan(values).any(1)])
    scale_hash = digest(np.stack([scaler.mean_, scaler.scale_]))
    for b, row in enumerate(source["rows"]):
        check(row["starts"] == expected[b*24:(b+1)*24], "Incorrect start selection")
        hist = np.zeros((24, 5, 2), dtype=np.float32)
        for j, (i,t) in enumerate(row["starts"]):
            if t:
                end = starts[i]+t
                n = min(t, 5)
                hist[j, -n:] = np.nan_to_num(u[end-n:end])
        trace = row["rollout"]["trace"]
        check(trace["initial_history_sha256"] == digest(hist) and trace["action_statistics_sha256"] == scale_hash,
              "History or training action statistics mismatch")
    manifest = read(home/"meta/e1_MANIFEST.json")
    group = next(r for r in manifest["training_seeds"] if r["seed"] == source["train_seed"])
    shard = next(r for r in group["shards"] if r["task"] == task)
    check(sha256_file(home/shard["path"]) == shard["sha256"] == source["checkpoint"]["sha256"],
          "Model mismatch")


def replay_rotation(t: dict, calls: list[dict], index: int, mode: str, stats: np.ndarray) -> list[float]:
    """Recompute the within-episode correction from the two nominal motion records."""
    logged = t["plans"][index]
    if index == 0:
        check(logged["unmodified_plan_sha256"] == calls[0]["plan_sha256"], "Cold plan not original")
        return []
    slots = calls[1]["slots"]
    first = unpack(t["motion_latents"][0], stream.BATCH)[slots]
    second = unpack(t["motion_latents"][1], len(slots))
    check(np.allclose(first[:, 1], second[:, 1], rtol=2e-5, atol=1e-5), "Goal changed")
    def raw(x):
        return x.reshape(-1, 25, 2)*stats[1]+stats[0]
    a = raw(array(t["before_prior"][0]))[slots]
    b = raw(array(logged["unmodified_plan"]))
    check(logged["unmodified_plan"]["sha256"] == logged["unmodified_plan_sha256"], "Missing second reference")
    final = raw(plan(logged["final_plan"], calls[1]))
    check(np.allclose(np.square(first[:, -1]-second[:, 0]).mean(1), logged["endpoint_mse"],
                      rtol=2e-5, atol=1e-7), "Wrong observation residual")
    estimate = []
    cfg = {"gain": .5, "max_angle": 1.05, "mode": mode}
    for i in range(len(slots)):
        valid, angle, expected, sign = reconstruct(first[i], second[i], a[i], b[i], cfg)
        check(np.allclose(expected, final[i], rtol=1e-4, atol=1e-4)
              and valid == logged["accepted"][i] and abs(angle-logged["rotation_angle"][i]) < 1e-4
              and abs(sign-logged["signed_primitive_rotation"][i]) < 1e-4,
              "Incorrect real-time turn")
        if valid:
            estimate.append(logged["signed_primitive_rotation"][i])
    return estimate


def check_actions(roll: dict, base: dict, task: str, arm: str, hidden: str,
                  before: dict, expected_heading: float) -> tuple:
    """The raw solve is logged before cross-batch compensation. Validate the issued commands too."""
    t, ref = roll["trace"], base["trace"]
    calls = t["solver_calls"]
    n = stream.BATCH
    stats = np.asarray(t["primitive_mean_scale"])
    check(roll["heading"] == expected_heading and stats.shape == (2, 2)
          and digest(stats) == t["action_statistics_sha256"], "Prior or action stats changed")
    check(calls[0] == ref["solver_calls"][0] and all(t[k] == ref[k] for k in (
        "initial_history_sha256", "action_statistics_sha256")), "Unpaired initial Direct solve")
    outcomes = roll["episode_successes"]
    live = t["live_steps"]
    check(len(outcomes) == len(live) == n and set(outcomes) <= {0, 1}
          and all(0 < k <= 50 and (s or k == 50) for s,k in zip(outcomes,live)), "Wrong denominator")
    timing = roll["solver_timing"]
    check(len(calls) == timing["num_solves"] == (max(live)+24)//25
          and timing["forward_calls_sum"] == 5*len(calls)
          and timing["candidate_action_sequences_sum"] == timing["get_cost_calls_sum"] == 0,
          "Extra planning or search")
    actual = {"task": task, "split": "dev", "actuator": hidden, "n_eval": n, **roll}
    sent, plant = executed(actual), applied(actual)
    if task == "tworoom":
        plant = np.clip(plant, -1., 1.)
    check(len(t["after_prior"]) == len(t["before_prior"]) == len(calls), "Missing issued plans")
    check(t["primitive_steps"] == max(live), "Rollout length mismatch")
    mode = stream.ARMS[arm][0]
    estimates, queries = [], []
    for j, call in enumerate(calls):
        slots = [i for i in range(n) if live[i] > 25*j]
        check(call["slots"] == slots and call["step"] == 25*j, "Wrong survivors")
        base_plan = plan(t["before_prior"][j], call)
        issued = array(t["after_prior"][j]).reshape(len(slots), 25, 2)
        if mode and mode.startswith("transport_"):
            estimates = replay_rotation(t, calls, j, mode, stats)
            if j:
                check(t["plans"][j]["max_previous_action_error"] < 1e-4, "Stale input history")
        angles = np.full(len(slots), expected_heading, dtype=float)
        if j and arm.startswith("late_"):
            info = t["plans"][1]
            lookups = [query_heading(before, d, ok, arm.rsplit("_", 1)[-1], .15)
                       for d, ok in zip(info["signed_primitive_rotation"], info["accepted"])]
            check(t["late_lookups"] == [list(p) for p in lookups], "Unexpected readout or cross-slot lookup")
            angles = np.asarray([p[1] for p in lookups])
            queries = [p[0] for p in lookups]
        xyz = base_plan*stats[1]+stats[0]
        uv = issued*stats[1]+stats[0]
        expected = (xyz[...,0]+1j*xyz[...,1])*np.exp(1j*angles[:, None])
        check(np.allclose(expected, uv[...,0]+1j*uv[...,1], rtol=3e-6, atol=2e-6), "Physical transport error")
        check(np.array_equal(base_plan[angles == 0], issued[angles == 0]), "Neutral controller changed command")
        for i, slot in enumerate(slots):
            count = min(live[slot]-25*j,25)
            check(np.allclose(sent[25*j:25*j+count,slot], uv[i,:count], rtol=3e-6, atol=2e-6),
                  "Issued commands differ from transmitted commands")
    if not expected_heading:
        check(t["first_plan_executed_sha256"] == ref["first_plan_executed_sha256"]
              and len(calls) == len(ref["solver_calls"]), "Unexpected action before first feedback")
        if len(calls) == 2:
            check(calls[1]["inputs"] == ref["solver_calls"][1]["inputs"]
                  and calls[1]["slots"] == ref["solver_calls"][1]["slots"], "Second solve inputs differ")
            if mode and mode.startswith("transport_"):
                check(t["plans"][1]["unmodified_plan_sha256"] == ref["solver_calls"][1]["plan_sha256"],
                      "Different Direct plans before intervention")
    if arm == "identity":
        check(t["all_actions_sha256"] == ref["all_actions_sha256"] and calls == ref["solver_calls"]
              and live == ref["live_steps"] and outcomes == base["episode_successes"], "Identity changed rollout")
    return estimates, queries, plant


def contrast(y, x) -> dict:
    u, v = np.asarray(y), np.asarray(x)
    return {"n": len(y), "success": int(u.sum()), "baseline": int(v.sum()), "rescued": int((u>v).sum()),
            "harmed": int((u<v).sum()), "delta": float((u-v).mean()) if len(u) else None}


def changed_plant(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Peak L2 change over the prefix both policies actually executed."""
    n = min(len(a),len(b))
    difference = a[:n].astype(np.float64)-b[:n]
    return np.linalg.norm(np.where(np.isfinite(difference),difference,0.),axis=-1).max(0)


def compare_plant(a: np.ndarray, b: np.ndarray, outcomes: dict, reference: dict) -> int:
    changed = changed_plant(a,b) > 0.
    diff = np.not_equal(outcomes["episode_successes"], reference["episode_successes"])
    check(np.all(changed | ~diff), "Outcome changed without an applied command difference")
    return int(changed.sum())


def route_stats(rows: list[dict]) -> dict:
    """Separate detector opportunities from subsequent deployment and refinement."""
    panels = defaultdict(Counter)
    for i,row in enumerate(rows):
        kind = "cold" if not i else "boundary" if row["segment"] != rows[i-1]["segment"] else "steady"
        active = panels[kind]
        event, prev = row["event"], row["prior"]
        action = event["operation"]
        slot_change = action in ("recall", "allocate", "recycle")
        active["opportunities"] += 1
        active["slot_change"] += int(slot_change)
        active["no_slot_change"] += int(not slot_change)
        active["refine"] += int(action == "refine")
        active["return_origin"] += int(action == "recall" and event["after"]["slot"] == 0)
        active["change_value"] += int(prev["heading"] != event["after"]["heading"])
        if i+1 < len(rows):
            active["next_exists"] += 1
            if slot_change:
                active["next_same_condition"] += int(rows[i+1]["segment"] == row["segment"])
    return {name:dict(c) for name,c in panels.items()}


def verify_stream(data: dict, direct: dict) -> dict:
    arm = data["arm"]
    rows = data["rows"]
    task = data["task"]
    cfg = HeadingConfig(stream.ARMS[arm][1])
    check(data["config"] == vars(cfg), "Different online learner")
    learner = HeadingMemory(cfg)
    for k in ("script_hashes","task","train_seed","gpu","versions","render","scope","smoke","manifest",
              "statistics_episodes","checkpoint","contract","plan","offset_steps","max_steps","batch_size"):
        check(data[k] == direct[k], "Unpaired stream "+k)
    check(data["plan"] == {"horizon": 5,"receding_horizon": 5,"action_block": 5}
          and data["batch_size"] == 24 and data["offset_steps"] == 25 and data["max_steps"] == 50,
          "Different protocol")
    check(data["scope"] == "development_only_online_heading" and data["checkpoint"]["state_dict_load"] == "strict",
          "Unexpected scope or checkpoint")
    schedule = stream.SMOKE if data["smoke"] else stream.SCHEDULE
    tasks = [(i,k) for i,(k,length) in enumerate(schedule) for _ in range(length)]
    check(len(tasks) == len(rows) == len(direct["rows"]), "Missing batches")
    ids = [i for r in rows for i,_ in r["starts"]]
    check(len(ids) == len(set(ids)) == 24*len(tasks), "Repeated original episodes")
    last, recall = -1, None
    seen = defaultdict(set)
    deployed = defaultdict(set)
    batch_rows, recalled = [], []
    ops = Counter()
    late = arm.startswith("late_")
    for i, (row, original) in enumerate(zip(rows,direct["rows"])):
        phase, hidden = tasks[i]
        check((row["segment"],row["hidden"]) == (phase,hidden) and row["batch"] == i
              and row["starts"] == original["starts"], "Different environment sequence")
        before = learner.begin()
        check(before == row["prior"], "Not using the previous committed state")
        angle = 0. if late else before["heading"]
        r, ref = row["rollout"], original["rollout"]
        check(last < r["rollout_started_ns"] <= r["rollout_finished_ns"] <= row["committed_ns"],
              "Update before action completion or overlapping batches")
        last = row["committed_ns"]
        estimates, queries, plant = check_actions(r,ref,task,arm,hidden,before,angle)
        teacher = applied({"task": task, "split": "dev", "actuator": hidden, "n_eval": 24, **ref})
        if task == "tworoom":
            teacher = np.clip(teacher, -1., 1.)
        changed = compare_plant(plant, teacher, r,ref)
        event = learner.finish([float(e - before["heading"]) if late else e for e in estimates])
        check(event == row["event"], "Updated from unobserved data or wrong slots")
        ops[event["operation"]] += 1
        outcome = contrast(r["episode_successes"],ref["episode_successes"])
        row_summary = {**outcome, "batch": i, "segment": phase, "actuator": hidden,
                       "switch": i>0 and phase != tasks[i-1][0], "operation": event["operation"],
                       "heading_deg": math.degrees(angle), "n_replanned": sum(l>25 for l in r["trace"]["live_steps"]),
                       "n_accepted": len(estimates), "effective_change":changed,
                       "effective_over_1e_4":int((changed_plant(plant,teacher)>1e-4).sum()),
                       "n_slots_before":before["count"], "n_slots_after":event["after"]["count"],
                       "dormant_lookups": sum(x>0 and x!=before["slot"] for x in queries)}
        batch_rows.append(row_summary)
        shadow = row["fresh_fit_fork"]
        check((shadow is not None) == (arm == "ring_bank" and recall is not None),
              "Expected exactly one matched next-batch intervention following recall")
        if recall is not None and not late:
            # A prior used on the wrong regime or the protected origin is
            # not evidence of recalling a previously learned control skill.
            slot, version = before["slot"], before["version"]
            prev = rows[i-1]["prior"]
            check(slot != prev["slot"] and prev["versions"][slot] == version
                  and before["vectors"][slot] == prev["vectors"][slot], "Relearned before first use")
            prior_uses = seen[slot,version]
            revisit = any(k == hidden and j < phase for j,k in prior_uses)
            affected = any(k == hidden and j < phase for j,k in deployed[slot,version])
            source_domain = rows[version-1]["hidden"] if version else None
            item = {"first_batch": i, "slot":slot, "version": version, "origin": slot == 0,
                    "last_learned_on": source_domain, "matches_current": source_domain == hidden,
                    "learned": slot != 0 and version > 0, "previously_used": bool(prior_uses),
                    "same_condition_on_earlier_visit": revisit, "crossed_switch": row_summary["switch"],
                    "changed_action_on_earlier_visit": affected,
                    "prior_applied_at_start": not late}
            if shadow is not None:
                check(last < shadow["rollout_started_ns"] <= shadow["rollout_finished_ns"], "Fork contamination")
                last = shadow["rollout_finished_ns"]
                _,_,alternative = check_actions(shadow,ref,task,arm,hidden,before,recall)
                item["changed_vs_fresh"] = compare_plant(plant, alternative, r, shadow)
                item["changed_vs_fresh_over_1e_4"] = int((changed_plant(plant,alternative)>1e-4).sum())
                item["vs_fresh"] = contrast(r["episode_successes"], shadow["episode_successes"])
            recalled.append(item)
        if not late:
            seen[before["slot"],before["version"]].add((phase,hidden))
            if before["slot"] and np.any(changed_plant(plant[:25],teacher[:25]) > 1e-4):
                deployed[before["slot"],before["version"]].add((phase,hidden))
        recall = (float(np.clip(before["heading"]+event["median"],-cfg.max_heading,cfg.max_heading))
                  if event["operation"] == "recall" else None)
    return {"by_batch": batch_rows, "operations": dict(ops), "early_recall_exposure": recalled,
            "switch_opportunities":route_stats(rows),
            "last_unexecuted_recall": recall is not None}


def total(rows: list[dict]) -> dict:
    fields = ("n","success","baseline","rescued","harmed","n_replanned","n_accepted",
              "effective_change","effective_over_1e_4","dormant_lookups")
    result = {k: sum(r[k] for r in rows) for k in fields}
    result["delta"] = ((result["success"]-result["baseline"])/result["n"] if result["n"] else None)
    return result


def pair_streams(left: dict, right: dict) -> dict:
    """Report success and resource-matched stream comparisons, keeping switch batches separate."""
    panels = defaultdict(lambda: ([],[]))
    late = left["arm"] == "late_ring_bank" and right["arm"] in ("late_ring_active", "late_ring_origin")
    for i,(x,y) in enumerate(zip(left["rows"],right["rows"])):
        check(x["starts"] == y["starts"] and x["hidden"] == y["hidden"], "Unpaired comparison")
        if late:
            check(x["event"] == y["event"] and x["prior"] == y["prior"], "Different earlier evidence")
            check(x["rollout"]["trace"]["before_prior"] == y["rollout"]["trace"]["before_prior"],
                  "Different plans before delayed readout")
        is_switch = i>0 and left["rows"][i-1]["segment"] != x["segment"]
        for name in ("all","switch" if is_switch else "other"):
            panels[name][0].extend(x["rollout"]["episode_successes"])
            panels[name][1].extend(y["rollout"]["episode_successes"])
    return {k:contrast(*values) for k, values in panels.items()}


def late_effects(full: dict, active: dict, origin: dict) -> dict:
    """Condition-specific, versioned lookup effects relative to the active-only bank."""
    metrics = Counter()
    old_hits = []
    history = defaultdict(set)
    rows = full["rows"]
    for row, restrict, zero in zip(rows, active["rows"], origin["rows"]):
        check(row["prior"] == zero["prior"] and row["event"] == zero["event"],
              "Origin-only queries changed online fitting")
        check(row["prior"] == restrict["prior"] and row["event"] == restrict["event"],
              "Delayed retrieval lacks matched history")
        prior, phase, hidden = row["prior"], row["segment"], row["hidden"]
        def plant(r):
            a = applied({"task":full["task"], "split":"dev", "actuator":hidden, "n_eval":24, **r["rollout"]})
            return np.clip(a,-1.,1.) if full["task"] == "tworoom" else a
        r, other = row["rollout"], restrict["rollout"]
        a, b = plant(row), plant(restrict)
        compare_plant(a,b,r,other)
        changes = changed_plant(a,b)
        # Requiring actual past use excludes queries that did not materially
        # change any environment input compared to the origin-only rule.
        diff_origin = changed_plant(a,plant(zero))
        t = r["trace"]
        metrics["started"] += 24
        if len(t["solver_calls"]) == 1:
            check(not changes.any(), "Changed before second solve")
            continue
        live = t["solver_calls"][1]["slots"]
        info = t["plans"][1]
        metrics["replanned"] += len(live)
        metrics["accepted"] += sum(info["accepted"])
        used = set()
        for j, (slot,delta) in enumerate(t["late_lookups"]):
            i = live[j]
            metrics["queries"] += 1
            category = ("rejected" if slot < 0 else "origin" if slot == 0 else
                        "active" if slot == prior["slot"] else "dormant")
            metrics[category] += 1
            if slot > 0 and delta != 0. and diff_origin[i] > 1e-4:
                used.add((slot,prior["versions"][slot]))
            if category != "dormant":
                check(not changes[i], "Change without dormant prototype")
                continue
            version = prior["versions"][slot]
            check(0 < version <= row["batch"], "Retrieved unlearned or future prototype")
            previous_use = history[slot,version]
            learned = rows[version-1]["hidden"]
            same_earlier = any(k == hidden and p < phase for p,k in previous_use)
            material = bool(changes[i]>1e-4)
            causal = bool(learned == hidden and same_earlier and material and delta)
            gain = r["episode_successes"][i]-other["episode_successes"][i]
            metrics["different_condition_at_write"] += int(learned != hidden)
            metrics["same_condition_prior_use"] += int(same_earlier)
            metrics["changed_over_1e_4"] += int(material)
            metrics["matched_revisit_changed"] += int(causal)
            metrics["all_rescued"] += int(gain > 0)
            metrics["all_harmed"] += int(gain < 0)
            metrics["revisit_rescued"] += int(causal and gain>0)
            metrics["revisit_harmed"] += int(causal and gain<0)
            old_hits.append({"batch":row["batch"], "live_slot":i, "prototype":slot, "version":version,
                             "hidden":hidden, "learned_on":learned, "same_earlier_use":same_earlier,
                             "net_angle_deg":math.degrees(info["signed_primitive_rotation"][j]+delta),
                             "additional_angle_deg":math.degrees(delta), "peak_command_change":float(changes[i]),
                             "matched_revisit_changed":causal, "success_delta":gain})
        # Do not count multiple queries from a simultaneous batch as historical use.
        for key in used:
            history[key].add((phase,hidden))
    return {"counts":dict(metrics), "dormant":old_hits}


def audit_seed(folder: Path, task: str, seed: int, home: Path | None = None,
               smoke: bool = False) -> dict:
    paths = sorted(folder.glob(f"{task}-s{seed}-*.json"))
    data = {r["arm"]:r for p in paths for r in [read(p)]}
    check("direct" in data and "identity" in data and len(data) == len(paths), "No match for raw baseline")
    check((smoke or set(data) == set(stream.ARMS)) and data["direct"]["smoke"] == smoke, "Unbalanced arms")
    d = data["direct"]
    runtime = stream.hashes()
    if "frame" not in d["script_hashes"] and "frame" in runtime:
        # The completed development stream predates the frame adapter and
        # optional Cube scheduler. Verify the preserved v2 evaluator itself.
        root = home if home is not None else stream.e1.DEFAULT_HOME
        archived = root/"source/e1-v2/mqr_jepa_intact_eval.py"
        check(archived.is_file(), "Missing v2 development evaluator")
        runtime.pop("frame")
        runtime.pop("world")
        runtime["script"] = sha256_file(archived)
    check(task == d["task"] and seed == d["train_seed"] and d["script_hashes"] == runtime,
          "Source changed")
    if home:
        verify_dataset(d,home)
    reports, paired = {}, {}
    for k, control in data.items():
        audit = verify_stream(control,d)
        audit["total"] = total(audit["by_batch"])
        audit["switch"] = total([row for row in audit["by_batch"] if row["switch"]])
        audit["other"] = total([row for row in audit["by_batch"] if not row["switch"]])
        reports[k] = audit
    for method, controls in {
        "ring_bank": ("ring_once","ring_ema","ring_replace","swap_bank","sum_bank","command_bank",
                      "endpoint_bank","goal_bank","late_ring_bank"),
        "late_ring_bank": ("ring_once","late_ring_origin","late_ring_active","late_command_bank"),
    }.items():
        for ref in controls:
            if method in data and ref in data:
                paired[method+"_minus_"+ref] = pair_streams(data[method],data[ref])
    late = (late_effects(data["late_ring_bank"],data["late_ring_active"],data["late_ring_origin"])
            if {"late_ring_bank","late_ring_active","late_ring_origin"} <= set(data) else None)
    return {"task":task, "seed":seed, "smoke":smoke, "scope": d["scope"], "delayed_retrieval":late,
            "sha256":{p.name:sha256_file(p) for p in paths}, "reports":reports, "comparisons":paired}


def retrieval_totals(records: list[dict]) -> dict:
    """Separate new fits, unchanged recalls and real reuse under repeated conditions."""
    early = defaultdict(Counter)
    routing, late = defaultdict(Counter), Counter()
    for record in records:
        report = record["reports"].get("ring_bank", {})
        for name, stats in report.get("switch_opportunities", {}).items():
            routing[name].update(stats)
        if record["delayed_retrieval"]:
            late.update(record["delayed_retrieval"]["counts"])
        for r in report.get("early_recall_exposure", []):
            benefit = r["vs_fresh"]
            previous = r["changed_action_on_earlier_visit"]
            eligible = r["learned"] and previous and r["matches_current"]
            group = ("origin" if r["origin"] else "same_condition_revisit" if eligible
                     else "other_nonzero")
            for item in [early[group], early["all"]]:
                item.update({"batches": 1, "changed_over_1e_4": r["changed_vs_fresh_over_1e_4"]})
                item.update({k:benefit[k] for k in ("n","success","baseline","rescued","harmed")})
    return {"early_vs_refit":dict(early), "late_vs_active":dict(late),
            "switch_opportunities":dict(routing)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path)
    p.add_argument("--task", choices=("tworoom","pusht"), default="tworoom")
    p.add_argument("--train-seeds", nargs="+", type=int, default=[0,42,3072])
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(len(set(args.train_seeds)) == len(args.train_seeds) and set(args.train_seeds) <= {0,42,3072},
          "Duplicate or unsupported weight")
    records = [audit_seed(args.folder,args.task,s,args.home,args.smoke) for s in args.train_seeds]
    keys = sorted(records[0]["reports"])
    check(all(sorted(r["reports"]) == keys for r in records), "Arms differ across weights")
    totals = {}
    for k in keys:
        rows = [b for r in records for b in r["reports"][k]["by_batch"]]
        totals[k] = {"all":total(rows), "switch":total([b for b in rows if b["switch"]]),
                     "other":total([b for b in rows if not b["switch"]]),
                     "by_weight":[r["reports"][k]["total"]["success"] for r in records]}
        print(k,totals[k]["all"],totals[k]["by_weight"])
    data = {"totals":totals, "records":records, "script_sha256":sha256_file(Path(__file__)),
            "retrieval":retrieval_totals(records)}
    path = args.folder/("summary-"+"-".join(map(str,args.train_seeds))+".json")
    if args.verify or path.exists():
        check(read(path) == data,"Recomputed stream summary changed")
    else:
        write_json(path,data)


if __name__ == "__main__":
    main()
