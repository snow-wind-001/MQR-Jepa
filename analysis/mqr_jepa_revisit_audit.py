"""Validate the P0 development stream, including the first use of a restored prefix.

The full-state sensor carries explicit pulse addresses. The physical execution
layer is the same ContactServo for all arms. These are memory decisions under
the specified simulator and do not measure a learned low-level controller.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_route_a_audit import RESULTS, close, read, require
from experiments import mqr_jepa_route_a_p0 as runner
from mqr.jepa.route_a_p0_memory import P0ProtocolConfig, P0_ARM_NAMES, T2_DELAYS, T3_PHASES

DYNAMIC = "dynamic_noncomm_ortho_ring"
T1 = "T1_paired_order_overwrite"
T2 = "T2_unseen_addr_multikey_delay"
T3 = "T3_progressive_capacity_revisit"


def bits(s: str, n: int) -> np.ndarray:
    require(isinstance(s, str) and len(s) == n and set(s) <= {"0", "1"}, "Invalid outcome bits")
    return np.fromiter(map(int, s), dtype=int)


def verify_eval(r: dict, n: int, *, pairs: bool = True) -> dict:
    """Verify live rollouts, bilateral counterexamples and the base-only decision intervention."""
    require(r["n_episodes"] == n, "Wrong P0 denominator")
    raw = r["outcome_bits"]
    for k, field in (("success", "marginal_mujoco_success"), ("delivery", "physical_delivery_rate"),
                     ("correct_decision", "decision_accuracy")):
        close(bits(raw[k], n).mean(), r[field], field)
    ids = np.asarray(raw["pair_ids"])
    require(ids.shape == (n,), "Missing pair IDs")
    if pairs or "n_pairs" in r:
        unique, count = np.unique(ids, return_counts=True)
        require(len(unique) == r["n_pairs"] == n // 2 and np.all(count == 2) and np.min(ids) >= 0,
                "Counterexamples must be complete pairs")
        success = bits(raw["success"], n)[np.argsort(ids)]
        close(success.reshape(-1, 2).prod(axis=1).mean(), r["bilateral_pair_mujoco_success"], "Both correct")
    base = r.get("base_ring_only")
    full = bits(raw["correct_decision"], n)
    masked = bits(base["correct_decision_bits"], n) if base else full
    if base:
        close(masked.mean(), base["decision_accuracy"], "Base-only accuracy")
        close((full != masked).mean(), base["fraction_changed"], "Base-only disagreement")
    return {"rescued": int(sum(full > masked)), "harmed": int(sum(full < masked)), "n": n,
            "measured": base is not None, "known_rule": r["known_rule_decision_accuracy"]}


def verify_resources(resources: dict, episode_count: int, phase_length: int | None = None) -> list[dict]:
    b = resources["final_bytes_breakdown"]
    require(sum(b[k] for k in ("param_bytes", "active_state_bytes", "optimizer_bytes",
                               "candidate_buffer_bytes", "ogd_memory_bytes")) == b["non_replay_bytes"],
            "Component storage mismatch")
    require(b["total_resident_bytes"] == b["non_replay_bytes"] + b["shared_replay_window_bytes"],
            "Replay accounting mismatch")
    require(resources["peak_resident_bytes"] >= resources["stream_mean_resident_bytes"], "Peak below mean")
    events = []
    previous = -1
    last_count = 0
    for event in resources["sleep_wake_events"]:
        n, m = event["prev_active_rings"], event["new_active_rings"]
        step, src = event["episode_idx"], event["snapshot_episode"]
        action = "sleep_to_prefix" if n > m else "wake_to_prefix" if m > n else "restore_same_capacity"
        require(0 <= src < step < episode_count and step - src == event["snapshot_age"],
                "Checkpoint must be older than the decision")
        require(event["action"] == action and 1 <= min(n, m) <= max(n, m) <= event["total_rings"],
                "Restore type or active size mismatch")
        require(len(event["restored_ring_sha256"]) == m, "Restored ring count")
        require(all(re.fullmatch("[0-9a-f]{64}", h) for h in
                    [event["snapshot_sha256"], *event["restored_ring_sha256"]]), "Invalid snapshot digest")
        require(previous < step and last_count <= event["updates_at_restore"] <= resources["optimizer_updates"],
                "Non-monotonic or out-of-range restore")
        previous, last_count = step, event["updates_at_restore"]
        used = "first_prediction_sha256" in event
        require(used == (step + 1 < episode_count), "No verification of next prediction")
        require(not used or event["first_prediction_sha256"] == event["snapshot_sha256"],
                "Checkpoint changed before its first prediction")
        row = {"action": action, "reused_before_update": used, "episode": step, "snapshot_episode": src}
        if phase_length is not None:
            phase = T3_PHASES[step // phase_length]
            source_phase = T3_PHASES[src // phase_length]
            first = T3_PHASES[(step + 1) // phase_length] if used else None
            row.update(phase=phase, source_phase=source_phase, first_prediction_phase=first,
                       same_phase_revisit=bool(first and first.endswith("_revisit")
                                               and first == source_phase + "_revisit"))
        events.append(row)
    for event in resources["growth_events"]:
        require(0 <= event["episode_idx"] < episode_count, "Growth outside recorded stream")
        if "new_ring_idx" in event:
            require(event["operation"] in ("allocate", "recycle"), "Incorrect growth type")
    return events


def replay_capacity(resources: dict, n: int, limit: int) -> np.ndarray:
    """Reconstruct active capacity *after* each recorded online outcome."""
    total = active = 1
    events = sorted(resources["growth_events"] + resources["sleep_wake_events"], key=lambda e: e["episode_idx"])
    trace = np.ones(n, dtype=int)
    last_step = -1
    for e in events:
        i = e["episode_idx"]
        require(last_step < i < n, "Concurrent structural updates")
        last_step = i
        if "operation" in e:
            require(e["operation"] == ("allocate" if total == active else "recycle"),
                    "Misclassified reuse of dormant capacity")
            total += int(e["operation"] == "allocate")
            require(e["new_ring_idx"] == active and e["n_rings_after"] == total, "Growth trace mismatch")
            active += 1
        else:
            require(e["prev_active_rings"] == active and e["total_rings"] == total, "Bad restore prefix")
            active = e["new_active_rings"]
        require(1 <= active <= total <= limit, "Capacity bound exceeded")
        trace[i:] = active
    require(total == resources["n_rings_final"] and active == resources["n_active_rings_final"],
            "Final capacity differs from replay")
    return trace


def verify_record(row: dict, cfg: P0ProtocolConfig) -> dict:
    suites = row["suites"]
    require(set(suites) == {T1, T2, T3} and all(set(v) == set(P0_ARM_NAMES) for v in suites.values()),
            "Unbalanced P0 arms or suites")
    gates = row["antishortcut_gates"]
    require(all(gates[k] == 0 for k in ("T3_s1_revisit_overlap", "T3_s2_revisit_overlap", "T3_train_eval_overlap")),
            "Repeated T3 trajectory")
    result = {}
    for name in P0_ARM_NAMES:
        a, b, c = (suites[s][name] for s in (T1, T2, T3))
        decision = {"T1": verify_eval(a, cfg.t1_eval_pairs * 2)}
        online = bits(a["online_success_bits"], cfg.t1_online_episodes)
        close(online.mean(), a["online_stream_mean_success"], "T1 online")
        close(online[-100:].mean(), a["online_tail_100_success"], "T1 tail")
        t1_events = verify_resources(a["resources"], cfg.t1_online_episodes)
        target = bits(b["target_success_bits"], cfg.t2_target_episodes)
        close(target.mean(), b["target_online_mean_success"], "T2 online")
        t2_count = cfg.t2_target_episodes + cfg.t2_source_episodes
        t2_events = verify_resources(b["resources"], t2_count)
        if name == DYNAMIC:
            replay_capacity(a["resources"], cfg.t1_online_episodes, cfg.max_rings)
            replay_capacity(b["resources"], t2_count, cfg.max_rings)
        for length in T2_DELAYS:
            key = f"L{length}"
            decision[key] = verify_eval(b["per_delay"][key], cfg.t2_eval_pairs_per_delay * 2)
        close(np.mean([v["marginal_mujoco_success"] for v in b["per_delay"].values()]),
              b["mean_delay_mujoco_success"], "T2 mean")
        close(np.mean([v["bilateral_pair_mujoco_success"] for v in b["per_delay"].values()]),
              b["mean_delay_bilateral_success"], "T2 both")
        phases = c["phases"]
        require(set(phases) == set(T3_PHASES), "T3 phase set")
        for k in T3_PHASES:
            r = phases[k]
            decision[k] = verify_eval(r, cfg.t3_eval_episodes_per_phase)
            seq = bits(r["online_success_bits"], cfg.t3_episodes_per_phase)
            close(seq.mean(), r["online_prequential_success"], "T3 online")
            close(seq[:32].mean(), r["online_first_32_success"], "T3 first 32")
            close(seq[-120:].mean(), r["online_last_120_success"], "T3 tail")
            if k.endswith("_revisit"):
                decision[k + "_entry"] = verify_eval(r["entry_no_feedback"], cfg.t3_eval_episodes_per_phase)
            else:
                require(r["entry_no_feedback"] is None, "Unexpected no-feedback entry test")
        entry = [phases[k + "_revisit"]["entry_no_feedback"]["marginal_mujoco_success"] for k in ("S1", "S2")]
        post = [phases[k + "_revisit"]["marginal_mujoco_success"] for k in ("S1", "S2")]
        source = [phases[k]["marginal_mujoco_success"] for k in ("S1", "S2")]
        early = [phases[k + "_revisit"]["online_first_32_success"] for k in ("S1", "S2")]
        close(np.mean(source) - np.mean(entry), c["pre_feedback_old_task_drop"], "Entry drop")
        close(np.mean(source) - np.mean(post), c["old_task_drop_raw"], "Post-learning drop")
        close(np.mean(post), c["revisit_mean_success"], "Post-learning revisit")
        close(np.mean(early), c["revisit_early32_mean_success"], "Early online revisit")
        events = verify_resources(c["resources"], cfg.t3_episodes_per_phase * len(phases),
                                  cfg.t3_episodes_per_phase)
        if name == DYNAMIC:
            trace = replay_capacity(c["resources"], cfg.t3_episodes_per_phase * len(phases), cfg.max_rings)
            for phase, active in zip(T3_PHASES, trace.reshape(len(phases), -1)):
                close(active.mean(), phases[phase]["phase_mean_active_rings"], "Active rings mismatch")
        stream = "".join(phases[k]["online_success_bits"] for k in T3_PHASES)
        for event in events:
            if event["reused_before_update"]:
                event["first_prediction_success"] = int(stream[event["episode"] + 1])
        growth = Counter(v.get("operation", "readout") for v in c["resources"]["growth_events"])
        result[name] = {
            "entry": float(np.mean(entry)), "post": float(np.mean(post)), "early32": float(np.mean(early)),
            "first_visit": float(np.mean(source)), "events": events, "growth": dict(growth),
            "decision_interventions": decision, "t1_restores": t1_events, "t2_restores": t2_events,
        }
    return result


def audit(folder: Path, seeds: tuple = runner.DEV_SEEDS) -> dict:
    cfg = P0ProtocolConfig(train_device="cuda:0")
    raw, files, audits = [], {}, {}
    first_env = None
    for s in seeds:
        require(s in runner.DEV_SEEDS, "Expected development seeds")
        path = folder / f"p0-{s}.json"
        data = read(path)
        env = {k: v for k, v in data["environment"].items() if k != "wall_clock_seconds"}
        if first_env is None:
            first_env = env
        require(env == first_env and env["code_sha256"] == runner._code_hashes(), "P0 environment changed")
        require(data["protocol_config"] == asdict(cfg) and data["split"] == "dev" and data["seeds"] == [s]
                and data["descriptive_only"] and not data["paired_hypothesis_tests"], "Incorrect seed cell")
        require(len(data["per_seed_records"]) == 1 and data["per_seed_records"][0]["seed"] == s, "Wrong seed")
        row = data["per_seed_records"][0]
        audits[str(s)] = verify_record(row, cfg)
        raw.append(row)
        files[path.name] = sha256(path.read_bytes()).hexdigest()
    output = runner.aggregate_p0_results(raw, cfg, split_name="dev")
    signs = np.array(list(product((-1, 1), repeat=len(seeds))))
    prev = 0.
    tests = sorted(output["paired_hypothesis_tests"], key=lambda t: t["p_sign_flip_exact"])
    for i, test in enumerate(tests):
        d = np.array(test["per_seed_diff"])
        p = float(np.mean(np.abs(signs @ d / len(d)) >= abs(d.mean()) - 1e-12))
        prev = min(1., max(prev, p * (len(tests) - i)))
        close(p, test["p_sign_flip_exact"], "Exact test")
        close(prev, test["p_holm_bonferroni"], "Family adjustment")
    output.pop("per_seed_records")
    output.update(audit_by_seed=audits, environment=first_env, input_sha256=files)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, default=RESULTS / "p0_cells")
    parser.add_argument("--output", type=Path, default=RESULTS / "p0_revisit_summary.json")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = audit(args.cells)
    if args.verify or args.output.exists():
        require(read(args.output) == out, "P0 summary mismatch")
    else:
        args.output.write_text(json.dumps(out, allow_nan=False, indent=2, sort_keys=True) + "\n")
    print("Audited", out["seeds"], out["gate_audit_summary"])


if __name__ == "__main__":
    main()
