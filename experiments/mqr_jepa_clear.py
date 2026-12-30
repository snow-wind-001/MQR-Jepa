"""Paired INTACT Direct and fixed E1 progress-memory runs on public CLEAR-LeWM v0.8.

The upstream runner, success gates, checkpoint loader and unmodified Direct
solver remain in use. The history subclass records actions for every arm and
attaches the memory only to the candidate arms. No E1 outcome file is opened.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import gc
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_clear_sources import EVAL, OUT, PROTOCOLS, TASKS, check, read
from analysis import mqr_jepa_clear_stopping as stopping
from analysis.mqr_jepa_intact_audit import REVISION, TRAIN, executed, paired
from experiments import mqr_jepa_cube_reset as cube_reset
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_world import CubeScheduler
from mqr.jepa import intact_ring
from mqr.jepa.intact_progress import ProgressConfig, ProgressMixin

HOME = e1.DEFAULT_HOME
CLEAR = HOME / "CLEAR-LeWM"
LEWM = ROOT/"UsedCode/JEPA/le-wm"
PIN = "ea27f4d6f469242e451ad30c93958fabdc45d129"
LEWM_PIN = "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac"
SELECTION = "3e5eece092ae13025c5aa045e6700220e751f450ecf5667db1463a99cb51b182"
ORDER = ("pusht", "tworoom", "reacher", "cube")
ARMS = ("direct", "identity", "progress_ring")
CONTROLS = ("progress_sum", "progress_swap", "progress_endpoint")
MANIFESTS = CLEAR/"manifests/v0.8"
sha = e1.sha256_file


def arms(task: str) -> tuple:
    return ARMS+CONTROLS if task == "pusht" else ARMS


def git(directory: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def provenance() -> dict:
    """Verify source trees and manifest hashes. The original E1 lock is read-only."""
    for path, rev in ((e1.REFERENCE, REVISION), (CLEAR, PIN), (LEWM, LEWM_PIN)):
        check(git(path, "rev-parse", "HEAD") == rev and not git(path, "status", "--porcelain"),
              f"Need a clean checkout of {path.name} at {rev}")
    check(git(CLEAR, "rev-parse", "HEAD:third_party/le-wm") == LEWM_PIN, "Unexpected LeWM source")
    source = panel.selection(OUT.parent/"e1_official", SELECTION)
    spec = panel.validate_lock(source)
    check(spec["candidate"] == "progress_ring", "Unexpected E1 selection")
    files = (Path(__file__), Path(stopping.__file__), Path(cube_reset.__file__),
             ROOT/"analysis/mqr_jepa_clear_protocol.md",
             ROOT/"analysis/mqr_jepa_clear_audit.py",
             ROOT/"analysis/mqr_jepa_clear_sources.py", e1.REFERENCE/"clear_eval.py",
             e1.REFERENCE/"prior_only_solver.py")
    return dict(clear=PIN, intact=REVISION, lewm=LEWM_PIN, e1_design=SELECTION,
                code={str(p.relative_to(ROOT)): sha(p) for p in files},
                runner=panel.tree_digest(CLEAR/"clear_lewm"), upstream=panel.tree_digest(LEWM/"config"),
                manifests={str(p.relative_to(MANIFESTS)): sha(p) for p in sorted(MANIFESTS.glob("*/*-n100.json"))},
                settings={m: panel.settings(m, .5, .75) for m in ARMS+CONTROLS},
                hardware=panel.environment(), order=list(ORDER), trials={task:list(arms(task)) for task in ORDER},
                protocols=["strict", "moderate"], draws=list(EVAL), training=list(TRAIN))


def manifest_name(level: str, seed: int) -> str:
    return f"{level}-seed{seed}-n100.json"


def rowname(train: int, draw: int, mode: str) -> str:
    return f"s{train}-e{draw}-{mode}.json"


def history(upstream: type, mode: str, trace: dict, config) -> type:
    """Attach the Direct trace without touching CLEAR's task-specific scoring."""
    with ExitStack() as scope:
        if mode.startswith("progress_"):
            scope.enter_context(patch.object(intact_ring, "DirectRingMixin", ProgressMixin))
        recorder = e1.instrumented_history(upstream, config, trace)

    class Recorded(recorder):
        def __init__(self, policy, initial_history):
            super().__init__(policy, initial_history)
            trace["budget"] = [int(getattr(policy.cfg, k)) for k in ("horizon", "receding_horizon", "action_block")]
            check(trace["budget"] == [5, 5, 5], "Unexpected Direct plan budget")
            trace["_solver"] = policy.solver
    return Recorded


def budget(row: dict) -> None:
    """Validate the real number of calls. The inherited CEM defaults are unused by Direct."""
    t, n, timing = row["trace"], row["n_eval"], row["solver_timing"]
    calls = t["solver_calls"]
    check(t["budget"] == [5, 5, 5] and 1 <= t["primitive_steps"] <= 50
          and len(calls) == (t["primitive_steps"]+24)//25 == len(t["module_inputs"])
          and timing["num_solves"] == len(calls) and timing["forward_calls_sum"] == 5*len(calls),
          "Wrong planning schedule")
    keys = ("get_cost_calls", "candidate_action_sequences", "candidate_action_steps",
            "configured_candidate_sequences_per_solve", "final_mean_rescored_sequences")
    check(all(timing[k+"_sum"] == 0 for k in keys), "Unexpected search")
    check(len(t["live_steps"]) == len(row["episode_successes"]) == n
          and all(0 < l <= t["primitive_steps"] and (l == 50 or y) for l, y in
                  zip(t["live_steps"], row["episode_successes"], strict=True)), "Incomplete execution")
    executed(row)
    check((row["mode"] == "direct" and "plans" not in t) or
          (row["mode"] != "direct" and len(t["plans"]) == len(calls)), "Wrong plan trace")
    for j, (call, uses) in enumerate(zip(calls, t["module_inputs"], strict=True)):
        slots = [i for i, v in enumerate(t["live_steps"]) if v > j*25]
        check(slots == call["slots"] and j*25 == call["step"] and len(slots) == len(call["per_slot_sha256"])
              and set(call["inputs"]) == {"pixels", "goal", "action"}, "Wrong survivors or inputs")
        counts = {"encoder": 2, "predictor": 5, "intent_actor": 5, "action_encoder": 11}
        check({k: len(v) for k, v in uses.items()} == counts
              and all(s[0] == len(slots) for shapes in uses.values() for s in shapes)
              and [s[1] for s in uses["predictor"]] == [1, 2, 3, 3, 3], "Changed network budget")
        if row["mode"] != "direct":
            a = t["plans"][j]
            n_real = len(slots) if j and row["mode"] != "identity" else 0
            check(a["slots"] == slots and a["online_updates"] == n_real and a["forward_calls"] == 5
                  and 0 <= a["nonzero_updates"] <= n_real and (not j or a["max_previous_action_error"] <= 1.e-4),
                  "Noncausal or unregistered update")


def validate(row: dict, *, task: str, train: int, draw: int, level: str,
             mode: str, facts: dict, design: str, smoke: bool = False) -> None:
    raw = row["upstream"]
    name = manifest_name(level, draw)
    entry = facts["manifests"][name]
    model_pack = next(pack for pack in read(HOME/"meta/e1_MANIFEST.json")["training_seeds"]
                      if pack["seed"] == train)
    shard = next(item for item in model_pack["shards"] if item["task"] == task)
    weights = row["checkpoint"]
    check(weights == raw["clean_checkpoint_audit"] and weights["sha256"] == shard["sha256"]
          and weights["bytes"] == shard["bytes"] and "checkpoints/"+weights["runtime_file"] == shard["path"]
          and weights["config_sha256"] == sha((HOME/shard["path"]).parent/"config.json"),
          "Wrong training seed or model")
    check(row["task"] == raw["task"] == task and row["train_seed"] == train and row["eval_seed"] ==
          raw["policy_seed"] == draw and row["mode"] == mode and row["protocol"] == level ==
          raw["protocol"]["name"] and row["selection"] == design, "Unpaired configuration")
    check(raw["benchmark_version"] == "v0.8" and raw["evaluation_protocol"] == "clear-lewm-v0.8"
          and raw["inference"]["solver_target"] == "prior_only_solver.PriorOnlySolver"
          and raw["evaluation_contract"]["search_initialization"] == "none-zero-search"
          and raw["sdpa"]["effective_policy"] == "math_only" and raw["solver"]["batch_size"] == 1
          and raw["protocol"]["goal_offset"] == 25 and raw["protocol"]["eval_budget"] == 50,
          "Mismatch in upstream Direct evaluation")
    check(row["starts"] == entry["starts"] and row["trace"]["initial_history_sha256"] ==
          entry["initial_history_sha256"] and row["manifest_sha256"] == raw["manifest_sha256"] == entry["sha256"]
          and row["trace"]["action_statistics_sha256"] == facts["action_statistics_sha256"],
          "Wrong manifest, history or scaling")
    ah = raw["action_history_protocol"]
    actual = raw["checkpoint"]["state_dict_audit"]
    check(actual["checkpoint_tensors"] == shard["tensors"] and
          row["physical_gpu_uuid"] == raw["execution_context"]["cuda_visible_devices"] and
          row["runtime_source_sha256"] == raw["runtime_source_sha256"] and
          all(sha(e1.REFERENCE/k) == v for k, v in raw["runtime_source_sha256"].items()),
          "Unexpected weight tensor count, hardware, or adapter source")
    check(actual["available"] and actual["strict_required"] and not actual["missing_keys"]
          and not actual["unexpected_keys"] and actual["checkpoint_tensors"] == actual["model_tensors"]
          and not raw["runtime"]["modified_stable_worldmodel_allowed"] and raw["clear_lewm_source"]["commit"] == PIN
          and not raw["clear_lewm_source"]["git_dirty"] and ah["slots"] == 5
          and not ah["target_action_visible"] and not ah["current_dataset_row_action_used"], "Reference audit failed")
    check(task != "reacher" or raw["runtime"]["reacher_task_termination_gate"], "Reacher termination leak")
    check(row["episode_successes"] == raw["episode_successes"] == raw["raw_world_metrics"]["episode_successes"]
          and row["successes"] == sum(row["episode_successes"]) and len(row["starts"]) == row["n_eval"]
          and row["n_eval"] == (8 if smoke else 100) and row["split"] == ("clear_smoke" if smoke else "clear_v08")
          and row["adapter"] == panel.settings(mode, .5, .75), "Incomplete score or changed adapter")
    budget(row)
    reset.validate(row)
    cube_reset.validate(row)


def upstream_record(path: Path, result: dict) -> dict:
    """Require the exact upstream wire format, including JSON lists for tuple-valued diagnostics."""
    expected = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    check(path.read_bytes() == expected.encode("utf-8"), "Changed raw record")
    return read(path)


def run_one(task: str, train: int, draw: int, level: str, mode: str, facts: dict,
            design: str, manifest: Path, smoke: bool) -> dict:
    """Evaluate exactly one complete manifest, collecting the unaltered upstream result."""
    import clear_eval as adapter
    import stable_worldmodel as swm
    check(Path(adapter.__file__).resolve() == e1.REFERENCE/"clear_eval.py", "Incorrect upstream adapter")
    policy = e1.checkpoint(HOME, task, train)
    trace, worlds, schedulers, physical = {}, [], [], []
    workers = 12 if task == "cube" else 1
    cfg = None if mode == "direct" else (intact_ring.RingConfig("identity") if mode == "identity"
                                         else ProgressConfig(mode))
    cls = history(adapter.StatefulActionHistoryPolicy, mode, trace, cfg)
    init = swm.World.__init__

    def track(world, *args, **kwargs):
        init(world, *args, **kwargs)
        worlds.append(world)
        if workers > 1:
            schedulers.append(CubeScheduler(world.envs, workers))

    t0 = time.time_ns()
    try:
        with TemporaryDirectory(dir=HOME/"cache") as tmp, ExitStack() as scope:
            args = adapter.build_parser().parse_args([
                "--clear-root", str(CLEAR), "--policy", policy, "--upstream-dir", str(LEWM),
                "--manifest", str(manifest), "--output", str(Path(tmp)/"upstream.json"),
                "--cache-dir", str(HOME), "--dataset-name", TASKS[task],
                "--dataset-path", str(HOME/"datasets"/(TASKS[task]+".h5")),
                "--mode", "direct", "--policy-label", "INTACT Direct" + ("" if cfg is None else " + "+mode),
                "--solver-batch-size", "1", "--sdpa-backend", "math", "--strict-checkpoint", "--cpu-threads", "1"])
            scope.enter_context(patch.object(adapter, "StatefulActionHistoryPolicy", cls))
            scope.enter_context(patch.object(swm.World, "__init__", track))
            receipt = scope.enter_context(reset.common_prefix(swm.World, draw)) if task == "pusht" else None
            cube = scope.enter_context(cube_reset.common_prefix(swm.World, draw)) if task == "cube" else None
            scope.enter_context(stopping.record(swm.World, task, level, physical))
            raw = adapter.run(args)
            end = time.time_ns()
            check(len(worlds) == 1, f"Expected one world, observed {len(worlds)}")
            raw = upstream_record(args.output, raw)
    finally:
        for scheduler in schedulers:
            scheduler.close()
        # CLEAR calls world.close itself. OGBench 1.2 may leave its renderer alive.
        for world in worlds:
            if task == "cube":
                for env in world.envs.envs:
                    obj = env.unwrapped
                    if getattr(obj, "_renderer", None) is not None:
                        obj._renderer.close()
                        obj._renderer = None
        worlds.clear()
        schedulers.clear()
    timing = trace.pop("_solver").timing_summary()
    trace["executed"] = e1.packed_array(np.stack(trace.pop("_executed")))
    if mode == "identity":
        trace["identity_latents"] = [e1.packed_array(torch.stack(v, dim=1).float().cpu().numpy())
                                     for v in trace.pop("_latents")]
    starts = [[p["episode_id"], p["start_step"]] for p in read(manifest)["pairs"]]
    env = panel.environment()
    record = dict(task=task, train_seed=train, eval_seed=draw, mode=mode, selection=design,
                  split="clear_smoke" if smoke else "clear_v08", protocol=level, starts=starts,
                  rollout_started_ns=t0, rollout_finished_ns=end,
                  adapter=asdict(cfg) if cfg else None, n_eval=len(starts), statistics="upstream_all",
                  episode_successes=list(map(int, raw["episode_successes"])), successes=sum(raw["episode_successes"]),
                  solver_timing=timing, manifest_sha256=sha(manifest), trace=trace, upstream=raw, physical=physical,
                  checkpoint=raw["clean_checkpoint_audit"], sdpa=raw["sdpa"], contract=raw["evaluation_contract"],
                  runtime_source_sha256=raw["runtime_source_sha256"], physical_gpu_uuid=env["gpu"],
                  action_history=raw["action_history_protocol"], render_environment=env["render"],
                  simulation_workers=workers, environment_seeds=raw["raw_world_metrics"].get("seeds"),
                  torch=raw["versions"]["torch"], versions=raw["versions"], script_sha256=sha(Path(__file__)),
                  adapter_sha256=e1.runtime_hashes()["adapter"],
                  evaluation_config={"protocol":raw["protocol"], "solver":raw["solver"], "inference":raw["inference"]})
    if receipt is not None:
        record["paired_reset"] = dict(receipt)
    if cube is not None:
        record["cube_reset"] = dict(cube)
    validate(record, task=task, train=train, draw=draw, level=level, mode=mode, facts=facts,
             design=design, smoke=smoke)
    record["stopping"] = stopping.audit(record, HOME, CLEAR)
    return record


def smoke_inputs(task: str, level: str, temp: Path) -> tuple[Path, dict, int]:
    """Generate a temporary non-benchmark list, excluding public E1 and CLEAR source episodes."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, str(CLEAR))
    from clear_lewm.manifests import generate_manifest
    from analysis.mqr_jepa_intact_audit import starts_from_rows

    dataset = HOME/"datasets"/(TASKS[task]+".h5")
    public = {pair["episode_id"] for p in (MANIFESTS/task).glob("*-n100.json") for pair in read(p)["pairs"]}
    with h5py.File(dataset, "r") as f:
        episodes = f["ep_idx" if "ep_idx" in f else "episode_idx"][:].ravel().astype(np.int64)
        step = f["step_idx"][:].ravel().astype(np.int64)
        public |= {e for s in EVAL for e, _ in starts_from_rows(episodes, step, s)}
        u = f["action"][:]
    scale = StandardScaler().fit(u[~np.isnan(u).any(axis=1)])
    seed = 55212
    data = generate_manifest(dataset, task, level, 100, seed)
    sample = [p for p in data["pairs"] if p["episode_id"] not in public][:8]
    check(len(sample) == 8, "Not enough disjoint diagnostic examples")
    a = np.zeros((8, 5, u.shape[1]), dtype=np.float32)
    for i, p in enumerate(sample):
        p["pair_id"] = i
        count = min(5, p["start_step"])
        if count:
            a[i, -count:] = np.nan_to_num(u[p["start_row"]-count:p["start_row"]])
    data["pairs"] = sample
    data["statistics"].update(num_eval=8, unique_episodes=8)
    data["split"] = "wiring_check_only"
    data.pop("created_utc", None)
    p = temp/"nonbenchmark.json"
    e1.write_json(p, data)
    lookup = dict(starts=[[r["episode_id"], r["start_step"]] for r in sample],
                  initial_history_sha256=e1.array_digest(a), sha256=sha(p))
    facts = dict(manifests={manifest_name(level, seed): lookup},
                 action_statistics_sha256=e1.array_digest(np.stack([scale.mean_, scale.scale_])))
    return p, facts, seed


def compare(base: dict, row: dict) -> dict:
    """Guard against reset, solver, checkpoint or upstream metric drift before comparison."""
    reset.validate(row, base.get("paired_reset"))
    cube_reset.validate(base)
    cube_reset.validate(row, base.get("cube_reset"))
    stopping.prefix(row, base)
    for k in ("criterion", "protocol", "checkpoint", "policy_seed", "manifest_sha256",
              "dataset_fingerprint", "environment", "execution_context", "clear_lewm_source"):
        check(base["upstream"][k] == row["upstream"][k], "Unpaired CLEAR " + k)
    return paired(base, row)


def smoke_test(task: str, level: str, target: Path) -> None:
    check(not target.exists() and OUT.resolve() not in target.resolve().parents, "Choose a new scratch location")
    sources = provenance()
    e1.bind_gpu()
    with TemporaryDirectory(dir=HOME/"cache") as work:
        path, facts, seed = smoke_inputs(task, level, Path(work))
        e1.write_json(target/"diagnostic.json", read(path))
        e1.write_json(target/"provenance.json", sources)
        for m in arms(task):
            r = run_one(task, 3072, seed, level, m, facts, "diagnostic", path, True)
            if m == "direct":
                base = r
            else:
                compare(base, r)
            e1.write_json(target/rowname(3072, seed, m), r)
            gc.collect()
            print("WIRING OK", task, level, m, flush=True)
    check(sources == provenance(), "Implementation changed")


def verify_lock(digest: str) -> dict:
    check(len(digest) == 64 and sha(OUT/"design.json") == digest, "Unexpected CLEAR design")
    locked = read(OUT/"design.json")
    check(locked["sources"] == provenance(), "CLEAR source drift")
    return locked


def run(task: str, level: str, digest: str) -> None:
    """Run one predeclared task and protocol. Resume only absent outputs."""
    design = verify_lock(digest)
    facts = read(OUT/"sources"/(task+".json"))
    check(facts["task"] == task, "Unmatched task")
    folder = OUT/task/level
    folder.mkdir(parents=True, exist_ok=True)
    for train, draw in product(TRAIN, EVAL):
        print("CLEAR", task, level, train, draw, flush=True)
        name = manifest_name(level, draw)
        manifest = MANIFESTS/task/name
        check(facts["manifests"][name]["sha256"] == sha(manifest) ==
              design["sources"]["manifests"][task+"/"+name], "Manifest changed")
        for mode in arms(task):
            path = folder/rowname(train, draw, mode)
            ticket = folder/"requests"/path.name
            if not ticket.exists():
                check(not path.exists(), "Missing launch record")
                panel.create(ticket, dict(selection=digest, start_ns=time.time_ns(), name=path.name,
                                          manifest=sha(manifest), input_sha=sha(OUT/"sources"/(task+".json"))))
            request = read(ticket)
            check(request["selection"] == digest and request["manifest"] == sha(manifest)
                  and request["name"] == path.name and request["input_sha"] == sha(OUT/"sources"/(task+".json")),
                  "Changed request")
            args = dict(task=task, train=train, draw=draw, level=level, mode=mode, facts=facts, design=digest)
            old = path.exists()
            if old:
                row = read(path)
                validate(row, **args)
                check(row["stopping"] == stopping.audit(row, HOME, CLEAR), "Changed physical trace")
            else:
                row = run_one(**args, manifest=manifest, smoke=False)
            check(design["created_ns"] <= request["start_ns"] <= row["rollout_started_ns"] <=
                  row["rollout_finished_ns"], "Changed invocation chronology")
            if mode == "direct":
                base = row
            else:
                compare(base, row)
            if not old:
                check(sha(OUT/"design.json") == digest and sha(Path(__file__)) == row["script_sha256"],
                      "Source or lock changed")
                e1.write_json(path, row)
            del row
            gc.collect()
        verify_lock(digest)
    print("COMPLETE", task, level, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="op", required=True)
    trial = actions.add_parser("smoke")
    trial.add_argument("--task", choices=ORDER, required=True)
    trial.add_argument("--level", choices=PROTOCOLS, default="strict")
    trial.add_argument("--out", required=True, type=Path)
    actions.add_parser("freeze")
    main_run = actions.add_parser("run")
    main_run.add_argument("--task", choices=ORDER, required=True)
    main_run.add_argument("--levels", nargs="+", choices=PROTOCOLS, default=["strict", "moderate"])
    main_run.add_argument("--selection", required=True)
    args = p.parse_args()
    if args.op == "smoke":
        smoke_test(args.task, args.level, args.out)
    elif args.op == "freeze":
        check(not (OUT/"design.json").exists() and not list(OUT.glob("*/*/s*-e*.json")), "Already started")
        snapshot = provenance()
        check(len(snapshot["manifests"]) == 24, "Incomplete CLEAR v0.8 release")
        panel.create(OUT/"design.json", dict(created_ns=time.time_ns(), sources=snapshot))
        print("Local design", sha(OUT/"design.json"))
    else:
        with (OUT/".running").open("a") as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify_lock(args.selection)
            panel.verify_assets(HOME, [args.task])
            e1.bind_gpu()
            for level in args.levels:
                run(args.task, level, args.selection)


if __name__ == "__main__":
    main()
