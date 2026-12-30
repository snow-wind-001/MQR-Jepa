"""Evaluate held-out Direct, fixed source calibration and causal alternatives via upstream eval.run."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, check_cell, dev_starts, executed, read
from experiments import mqr_jepa_clean_fit as fit
from experiments import mqr_jepa_clean_pusht as clean
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset
from mqr.jepa import arrival_control as control, arrival_live as live, intact_ring as base

HOME = e1.DEFAULT_HOME
PROTOCOL = ROOT/"analysis/mqr_jepa_arrival_live_protocol.md"
COMMON = ("direct", "identity")
LATE = ("joint_ring", "joint_fifo", "joint_swap", "joint_sum", "joint_scale", "joint_no_feedback",
        "joint_wrong_feedback", "joint_endpoint", "joint_no_action", "visual_scale")
EARLY = ("first_joint_ring", "first_joint_fifo", "first_joint_swap", "first_joint_sum", "first_joint_scale",
         "both_joint_ring")
ARMS = {"pilot": (*COMMON, *LATE, *EARLY), "validation": (*COMMON, *LATE),
        "diagnostic": (*COMMON, *EARLY, "joint_ring")}


def versions() -> dict:
    paths = (Path(__file__), Path(live.__file__), Path(control.__file__), PROTOCOL,
             ROOT/"analysis/mqr_jepa_arrival_content.py", ROOT/"analysis/mqr_jepa_arrival_live.py",
             ROOT/"analysis/mqr_jepa_actor_control.py", ROOT/"analysis/mqr_jepa_visual_failures.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py")
    return dict(**fit.versions(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths})


def directory(group: str, pilot: Path | None = None) -> Path:
    if group == "pilot":
        check(pilot is not None and HOME/"cache" in pilot.resolve().parents, "Keep pilots separate")
        return pilot.resolve()
    check(pilot is None and group in ARMS, "Unexpected origin group")
    return clean.DEV/("pusht-arrival-"+group)


def configuration(name: str, sha: str) -> live.LiveConfig:
    placement = "first" if name.startswith("first_") else "both" if name.startswith("both_") else "second"
    arm = name.removeprefix("first_").removeprefix("both_")
    return live.LiveConfig(arm, placement, sha)


def setup(group: str) -> tuple[dict, dict, dict, np.ndarray]:
    import h5py
    import hdf5plugin  # noqa: F401

    if group == "pilot":
        ref = fit.metric.OUTPUT
        manifests = {32171: HOME/"cache/dev-v2-pusht-400.json"}
        with h5py.File(HOME/"datasets/pusht_expert_train.h5", "r") as file:
            lengths = file["ep_len"][:].ravel()
        weights, n, stats = (3072,), 12, None
    else:
        ref = fit.FITTED
        paths, facts, lengths = clean.prepare()
        manifests = {k: paths[k] for k in clean.GROUPS[group]}
        weights, n, stats = TRAIN, 100, facts["action_statistics"]
        check(len(manifests) == {"validation": 12, "diagnostic": 6}[group], "Different split")
        check(read(ref)["code"] == fit.versions() and read(ref)["action_statistics"] == stats
              and read(ref)["lock"] == e1.sha256_file(clean.OUT/"design.json") and
              read(ref)["images"] == e1.sha256_file(fit.RENDERED), "Different supported model")
    state = read(ref)["weights"]
    data = dict(group=group, n=n, weights=list(weights), draws=list(manifests), arms=list(ARMS[group]),
                primary="first_joint_ring" if group == "diagnostic" else "joint_ring",
                manifests={str(d): e1.sha256_file(p) for d, p in manifests.items()}, common_scaler=stats,
                readouts=e1.sha256_file(ref), code=versions(), reference=panel.sources(), runtime=panel.environment())
    return data, state, manifests, lengths


def filename(w: int, draw: int, mode: str) -> str:
    return f"{clean.key(w, draw)}-{mode}.json"


def check_adapter(base_row: dict, row: dict, cfg: live.LiveConfig) -> None:
    """Validate actual calls and matched prefixes for either t6 or t31 intervention."""
    check(row["adapter"] == asdict(cfg), "Different fixed readout")
    t, bt = row["trace"], base_row["trace"]
    unchanged = ("split", "train_seed", "eval_seed", "task", "starts", "n_eval", "sdpa", "versions",
                 "torch", "checkpoint", "runtime_source_sha256", "physical_gpu_uuid", "action_history",
                 "manifest_sha256", "evaluation_config", "script_sha256", "environment_seeds", "contract",
                 "statistics", "render_environment", "actuator", "reference_commit")
    check(all(row[k] == base_row[k] for k in unchanged), "Changed protocol or origins")
    reset.validate(row)
    a, b = base_row["paired_reset"], row["paired_reset"]
    check(all(a[k] == b[k] for k in ("seeds", "reset_sha256", "restored_sha256"))
          and a["physical_prefix"][:5] == b["physical_prefix"][:5], "Incorrect paired initialization")
    check(t["solver_calls"][0]["inputs"] == bt["solver_calls"][0]["inputs"]
          and t["initial_history_sha256"] == bt["initial_history_sha256"] and
          t["action_statistics_sha256"] == bt["action_statistics_sha256"], "Different Direct inputs")
    lengths = np.asarray(t["live_steps"])
    check(len(lengths) == row["n_eval"] == len(row["episode_successes"]) and
          np.all((lengths >= 1) & (lengths <= 50)) and max(lengths) == t["primitive_steps"] and
          all(ok in (0, 1) and (ok or stop == 50) for stop, ok in zip(lengths, row["episode_successes"]))
          and sum(row["episode_successes"]) == row["successes"], "Inconsistent stop rule")
    timing = row["solver_timing"]
    calls = t["solver_calls"]
    check(len(calls) == timing["num_solves"] == len(t["plans"]) == len(t["module_inputs"])
          == (t["primitive_steps"]+24)//25 and timing["forward_calls_sum"] == 5*len(calls)
          and all(timing[k+"_sum"] == 0 for k in ("get_cost_calls", "candidate_action_sequences",
              "candidate_action_steps", "configured_candidate_sequences_per_solve",
              "configured_candidate_action_steps_per_solve", "candidate_sequences",
              "final_mean_rescored_sequences")), "Changed solve budget")
    for j, (call, work, plan) in enumerate(zip(calls, t["module_inputs"], t["plans"], strict=True)):
        slots = np.flatnonzero(lengths > 25*j).tolist()
        check(plan["batch"] == len(slots) and plan["slots"] == call["slots"] == slots and call["step"] == j*25
              and plan["forward_calls"] == 5 and plan["parameter_updates"] == 0 and
              plan["applied"] == (cfg.placement in ("both", ("first", "second")[j])) and
              (not j or 0 <= plan["max_previous_action_error"] <= 1.e-4), "Misrouted solve")
        expected = len(slots) if j and plan["applied"] and cfg.mode not in (
            "joint_scale", "visual_scale", "joint_no_feedback") else 0
        check(plan["online_updates"] == expected and 0 <= plan["nonzero_updates"] <= expected,
              "Missing or extra feedback")
        check(set(work) == {"encoder", "predictor", "intent_actor", "action_encoder"}
              and [len(work[k]) for k in ("encoder", "predictor", "intent_actor", "action_encoder")]
              == [2, 5, 5, 11] and [s[1] for s in work["predictor"]] == [1, 2, 3, 3, 3]
              and all(d[0] == len(slots) for shapes in work.values() for d in shapes), "Extra model call")
    if cfg.placement == "second":
        panel.validate_pair(base_row, row)
    actions = executed(row)
    old = executed(base_row)
    for slot, stop in enumerate(lengths):
        common = min(bt["live_steps"][slot], stop)
        active = 30 if cfg.placement == "second" else 5
        check(np.array_equal(old[:min(common, active), slot], actions[:min(common, active), slot]),
              "Early intervention")
        if np.array_equal(old[:common, slot], actions[:common, slot]):
            check(stop == bt["live_steps"][slot] and
                  row["episode_successes"][slot] == base_row["episode_successes"][slot],
                  "Different outcome without actual command change")


def validate(folder: Path, lock: str, design: dict, manifests: dict, lengths: np.ndarray,
             weight: int, draw: int, mode: str) -> dict:
    name = filename(weight, draw, mode)
    panel.bind_cell(folder, name, lock)
    row = read(folder/name)
    check((row["task"], row["train_seed"], row["eval_seed"], row["mode"], row["split"], row["actuator"],
           row["n_eval"]) == ("pusht", weight, draw, mode, "dev", "nominal", design["n"])
          and design["runtime"] == dict(gpu=row["physical_gpu_uuid"], render=row["render_environment"])
          and row["arrival_selection"] == lock and row["manifest_sha256"] == design["manifests"][str(draw)]
          and row["starts"] == dev_starts(read(manifests[draw])["splits"]["test"], lengths, design["n"], draw),
          "Unexpected input source")
    if design["common_scaler"] is not None:
        check(row["trace"]["action_statistics_sha256"] == design["common_scaler"], "Different scaler")
    if mode in COMMON:
        check_cell(row)
        reset.validate(row)
        if mode == "identity":
            panel.validate_pair(read(folder/filename(weight, draw, "direct")), row)
    else:
        check_adapter(read(folder/filename(weight, draw, "direct")), row, configuration(mode, design["readouts"]))
    raw = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
    check(row["upstream_sha256"] == e1.sha256_file(raw) and
          read(raw)["metrics"]["episode_successes"] == row["episode_successes"], "Upstream mismatch")
    return row


def run(folder: Path, lock: str, d: dict, state: dict, manifests: dict, lengths: np.ndarray) -> None:
    original = e1.run_cell

    def dispatch(evaluator, args, task, w, draw, mode, policy, _manifest, pairs, gpu):
        check(task == "pusht" and args.out == folder and args.n_dev == d["n"] and args.split == "dev"
              and draw in manifests and mode in d["arms"] and w in d["weights"], "Unknown cell")
        name = filename(w, draw, mode)
        if (folder/name).exists():
            return validate(folder, lock, d, manifests, lengths, w, draw, mode)
        panel.bind_cell(folder, name, lock, before=True)
        print("Arrival live", w, draw, mode, flush=True)
        text = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
        check(not text.exists(), "A previous attempt must be inspected")
        logfile = HOME/"log"/(folder.name+"-"+name+f"-{time.time_ns()}.txt")

        def factory(**kwargs):
            check(kwargs["mode"] == mode, "Wrong readout")
            return configuration(mode, d["readouts"])

        class Calibrated(live.ArrivalMixin):
            coefficients = state[str(w)]["frozen"]["fits"]

            @staticmethod
            def store_trace(values):
                return {k: e1.packed_array(v.detach().cpu().numpy()) for k, v in values.items()}

        def record(path, item):
            check(path == folder/name and versions() == d["code"], "Changed implementation")
            item.update(arrival_selection=lock, upstream_sha256=e1.sha256_file(text), paired_reset=dict(receipt))
            reset.validate(item)
            panel.create(path, item)

        new = mode not in COMMON
        with patch.object(e1, "write_json", record), reset.common_prefix(evaluator.swm.World, draw) as receipt, \
                patch.object(base, "RingConfig", factory if new else base.RingConfig), \
                patch.object(base, "DirectRingMixin", Calibrated if new else base.DirectRingMixin), \
                logfile.open("x") as log, redirect_stdout(log):
            original(evaluator, args, task, w, draw, mode, policy, manifests[draw], pairs, gpu)
        return validate(folder, lock, d, manifests, lengths, w, draw, mode)

    argv = [__file__, "--out", str(folder), "--tasks", "pusht", "--train-seeds", *map(str, d["weights"]),
            "--n-dev", str(d["n"]), "--eval-seeds", *map(str, d["draws"]), "--modes", *d["arms"]]
    with patch.object(e1, "MODES", e1.MODES+LATE+EARLY), patch.object(e1, "run_cell", dispatch), \
            patch.object(sys, "argv", argv):
        e1.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "freeze", "run"))
    parser.add_argument("group", choices=tuple(ARMS))
    parser.add_argument("--selection")
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    folder = directory(args.group, args.pilot)
    d, state, manifests, lengths = setup(args.group)
    if args.command in ("pilot", "freeze"):
        check(not folder.exists() and (args.command == "pilot") == (args.group == "pilot"), "Preserve results")
        panel.create(folder/"design.json", dict(design=d, created_ns=time.time_ns()))
        lock = e1.sha256_file(folder/"design.json")
        print("Selection", lock, flush=True)
        if args.command == "freeze":
            return
    else:
        lock = args.selection or ""
    check(panel.selection(folder, lock)["design"] == d, "Wrong frozen program")
    run(folder, lock, d, state, manifests, lengths)
    check(d == setup(args.group)[0], "Changed inputs")
    print("Completed", args.group, flush=True)


if __name__ == "__main__":
    main()
