"""Specify one E1 contrast before any official rollouts, then run or verify it.

All commands operate on a local results directory. This is a reproducibility
record, not external preregistration. Recovery runs only missing cells with
identical settings. A corrupt cell stops the run and is never overwritten.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
from hashlib import sha256
import importlib.metadata
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, REVISION, TASKS, TRAIN, audit, check, check_cell, paired, read
from analysis.mqr_jepa_intact_effects import MATCHED, contrast
from experiments import mqr_jepa_intact_eval as evaluator
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_assets import DATA, META, MODEL_REV, MODELS
from mqr.jepa.intact_frame import FRAME_MODES, FrameConfig
from mqr.jepa.intact_inverse import MODES as INVERSE_MODES, InverseConfig
from mqr.jepa.intact_progress import MODES as PROGRESS_MODES, ProgressConfig
from mqr.jepa.intact_replan import MODES as REPLAN_MODES, ReplanConfig
from mqr.jepa.intact_retention import MODES as RETENTION_MODES, RetentionConfig
from mqr.jepa.intact_ring import RingConfig
from mqr.jepa.intact_transport import TRANSPORT_MODES, TransportConfig

EVAL_PATH = ROOT / "experiments/mqr_jepa_intact_eval.py"
REPLAN_PATH = ROOT / "experiments/mqr_jepa_intact_replan.py"
INVERSE_PATH = ROOT / "experiments/mqr_jepa_intact_inverse.py"
RESET_PATH = ROOT / "experiments/mqr_jepa_intact_reset.py"
RETENTION_PATH = ROOT / "experiments/mqr_jepa_intact_retention.py"
PROGRESS_PATH = ROOT / "experiments/mqr_jepa_intact_progress.py"
RENDER = ("MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "PYOPENGL_PLATFORM", "LP_NUM_THREADS", "SDL_VIDEODRIVER")
PACKAGES = ("torch", "mujoco", "torchvision", "stable-worldmodel", "stable-pretraining", "transformers",
            "numpy", "scikit-learn", "hydra-core", "omegaconf", "gymnasium", "pymunk", "h5py", "hdf5plugin")


def settings(mode: str, gain: float, harmonic: float) -> dict | None:
    """Instantiate the real defaults so all bounds are visible before evaluation."""
    if mode == "direct":
        return None
    if mode in FRAME_MODES:
        return asdict(FrameConfig(mode, gain=gain))
    if mode in TRANSPORT_MODES:
        return asdict(TransportConfig(mode, gain=gain))
    if mode in REPLAN_MODES:
        check(harmonic == .75, "Replan does not accept an alternate harmonic setting")
        return asdict(ReplanConfig(mode, gain))
    if mode in INVERSE_MODES:
        check(harmonic == .75, "Inverse does not accept an alternate harmonic setting")
        return asdict(InverseConfig(mode, gain))
    if mode in RETENTION_MODES:
        check(harmonic == .75, "Retention does not accept an alternate harmonic setting")
        return asdict(RetentionConfig(mode, gain))
    if mode in PROGRESS_MODES:
        check((gain, harmonic) == (.5, .75), "Use the fixed progress design")
        return asdict(ProgressConfig(mode, gain, harmonic))
    check(mode in evaluator.MODES, "Unrecognized control")
    return asdict(RingConfig(mode, gain=gain, harmonic=harmonic))


def design(candidate: str, controls: list[str], gain: float, harmonic: float, workers: int) -> dict:
    check(candidate in MATCHED and controls and set(controls) <= set(MATCHED[candidate]),
          "A matched mechanism control is required")
    if candidate == "progress_ring":
        check(set(controls) == set(MATCHED[candidate]), "Include all progress comparisons")
    modes = ["direct", "identity", candidate, *controls]
    check(len(set(modes)) == len(modes) and 0 < gain <= 1 and 0 <= harmonic <= 1,
          "Repeated or inactive arm")
    check(1 <= workers <= 16, "Invalid Cube worker count")
    return {
        "split":"official", "tasks":list(TASKS), "train_seeds":list(TRAIN), "eval_seeds":list(EVAL),
        "n_eval":100, "modes":modes, "candidate":candidate, "gain":gain, "harmonic":harmonic,
        "controls":controls, "adapters":{m:settings(m, gain, harmonic) for m in modes},
        "actuator":"nominal", "workers":{t:workers if t == "cube" else 1 for t in TASKS},
        "missing_reset_seed":{"pusht":reset.RULE},
        "primary":"macro paired episode success difference, candidate minus direct",
        "replicates":"three training weights, two-sided paired sign flips",
        "reference":REVISION, "release":MODEL_REV, "checkpoints":MODELS,
        "datasets":{k:{"revision":v[1], "archive_sha256":v[4]} for k,v in DATA.items()},
        "expected_cells":len(TASKS)*len(TRAIN)*len(EVAL),
    }


def tree_digest(base: Path) -> str:
    """Bind relative paths as well as contents, ignoring interpreter caches."""
    files = {p.relative_to(base).as_posix():evaluator.sha256_file(p) for p in sorted(base.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    check(bool(files), "Empty source tree")
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def sources() -> dict:
    paths = [Path(__file__), ROOT/"analysis/mqr_jepa_e1_protocol.md",
             ROOT/"experiments/mqr_jepa_intact_assets.py", REPLAN_PATH, ROOT/"mqr/jepa/intact_replan.py",
             INVERSE_PATH, ROOT/"mqr/jepa/intact_inverse.py", RESET_PATH, RETENTION_PATH,
             ROOT/"mqr/jepa/intact_retention.py", ROOT/"analysis/mqr_jepa_intact_retention.py"]
    paths += [PROGRESS_PATH, ROOT/"mqr/jepa/intact_progress.py", ROOT/"analysis/mqr_jepa_intact_progress.py"]
    paths += [ROOT/f"analysis/mqr_jepa_intact_{n}.py" for n in (
        "audit", "effects", "features", "conditioning", "frame", "transport", "replan", "outcomes", "inverse")]
    swm = importlib.util.find_spec("stable_worldmodel")
    check(swm is not None and swm.origin is not None, "Use the released evaluation environment")
    return {**evaluator.runtime_hashes(), **{str(p.relative_to(ROOT)):evaluator.sha256_file(p) for p in paths},
            "upstream_config":tree_digest(evaluator.REFERENCE/"config"),
            "swm":tree_digest(Path(swm.origin).parent),
            "versions":{k:importlib.metadata.version(k) for k in PACKAGES}}


def environment() -> dict:
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    check(gpu.startswith("GPU-") and os.environ.get("CUDA_VISIBLE_DEVICES") == gpu,
          "Select physical GPU 0 by UUID")
    render = {k:os.environ.get(k) for k in RENDER}
    check(render["MUJOCO_GL"] == render["PYOPENGL_PLATFORM"] == "egl"
          and render["SDL_VIDEODRIVER"] == "dummy" and all(render.values()), "Specify renderer variables")
    return {"gpu":gpu, "render":render}


def create(path: Path, data: dict) -> None:
    """Do not overwrite a prior specification or outcome."""
    text = json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def make_lock(folder: Path, spec: dict, reason: str) -> None:
    check(reason.strip() and not list(folder.glob("*-s*-e*-*.json")), "Explain selection before evaluation")
    create(folder/"design.json", {"design":spec, "rationale":reason, "code":sources(),
                                  "runtime":environment(), "created_ns":time.time_ns()})


def selection(folder: Path, expected: str) -> dict:
    """Require an explicit previously recorded digest on every invocation."""
    check(len(expected) == 64 and evaluator.sha256_file(folder/"design.json") == expected,
          "Different selection, use the original design digest")
    return read(folder/"design.json")


def validate_lock(lock: dict) -> dict:
    d = lock["design"]
    expect = design(d["candidate"], d["controls"], d["gain"], d["harmonic"], d["workers"]["cube"])
    check(d == expect and bool(lock["rationale"].strip()), "Inconsistent E1 design")
    check(lock["code"] == sources(), "Source or protocol changed after selection")
    return d


def filenames(spec: dict) -> dict[str, tuple]:
    return {f"official-{t}-s{s}-e{e}-{m}.json":(t,s,e,m) for t,s,e,m in product(
        spec["tasks"], spec["train_seeds"], spec["eval_seeds"], spec["modes"])}


def validate_row(lock: dict, row: dict, key: tuple) -> None:
    d, code = lock["design"], lock["code"]
    task, _, _, mode = key
    check(key == tuple(row[k] for k in ("task", "train_seed", "eval_seed", "mode")), "Renamed cell")
    check(lock["created_ns"] < row["rollout_started_ns"] <= row["rollout_finished_ns"],
          "Cell predates selection")
    check(row["split"] == "official" and row["actuator"] == "nominal" and row["n_eval"] == d["n_eval"]
          and row["adapter"] == d["adapters"][mode] and row["simulation_workers"] == d["workers"][task],
          "Method, dataset or scheduler differs from recorded choice")
    check(row["render_environment"] == lock["runtime"]["render"]
          and row["physical_gpu_uuid"] == lock["runtime"]["gpu"], "Hardware or renderer mismatch")
    check(row["torch"] == code["versions"]["torch"]
          and all(code["versions"][k] == v for k,v in row["versions"].items()), "Runtime package mismatch")
    for name in ("script", "adapter", "motor", "transport", "frame", "world"):
        check(row[name+"_sha256"] == code[name], "Wrong implementation of "+name)
    check(row["runtime_source_sha256"] == {k:v for k,v in code.items() if k.endswith(".py") and "/" not in k},
          "Different upstream sources")
    check_cell(row)
    reset.validate(row)


def validate_pair(base: dict, row: dict) -> None:
    """Match pre-intervention physics as well as nominal plans and images."""
    reset.validate(base)
    reset.validate(row, base.get("paired_reset"))
    paired(base, row)


def bind_cell(folder: Path, name: str, expected: str, *, before: bool = False) -> None:
    """Write a per-cell request before launch and verify it on any later resume."""
    selection(folder, expected)
    ticket = folder/"requests"/name
    path = folder/name
    if before and not ticket.exists():
        check(not path.exists(), "Cannot retrospectively register a completed cell")
        create(ticket, {"selection_sha256":expected, "requested_ns":time.time_ns(), "cell":name})
    check(ticket.is_file(), "Missing original pre-run request")
    fact = read(ticket)
    check(fact["selection_sha256"] == expected and fact["cell"] == name,
          "Request did not belong to this selection")
    if before:
        check(not path.exists(), "Existing cell cannot be run again")
    else:
        check(fact["requested_ns"] < read(path)["rollout_started_ns"], "Late registration")


def inventory(folder: Path, lock: dict, complete: bool = False) -> set[str]:
    expected = filenames(lock["design"])
    existing = {p.name for p in folder.glob("*-s*-e*-*.json")}
    check(existing <= set(expected), "Unregistered result")
    if complete:
        check(existing == set(expected), "Incomplete registered panel")
    registration = evaluator.sha256_file(folder/"design.json")
    check(read(folder/"design.json") == lock, "Selection drift")
    tickets = {p.name for p in (folder/"requests").glob("*.json")}
    check(tickets <= set(expected), "Unregistered request")
    for name in sorted(tickets - existing):
        bind_cell(folder, name, registration, before=True)
    for name in sorted(existing):
        bind_cell(folder, name, registration)
        row = read(folder/name)
        task, train, draw, mode = expected[name]
        validate_row(lock, row, expected[name])
        if mode != "direct":
            reference = f"official-{task}-s{train}-e{draw}-direct.json"
            check(reference in existing, "Missing pre-intervention reference")
            validate_pair(read(folder/reference), row)
    return existing


def verify_assets(home: Path, tasks: list[str]) -> None:
    """Verify unpacked input bytes using the receipts from archive extraction."""
    for name, expected in META.items():
        check(evaluator.sha256_file(home/"meta"/("e1_"+name)) == expected, "Wrong metadata")
    for asset in [*MODELS, *tasks]:
        receipt = read(home/"meta"/f"verified-{asset}.json")
        expected = MODELS[asset] if asset in MODELS else DATA[asset][4]
        check(receipt["archive_sha256"] == expected, "Different input archive")
        if asset in tasks:
            check(set(receipt["output"]) == {"datasets/"+DATA[asset][3]}, "Missing task file")
        else:
            check(len(receipt["output"]) == 4, "Missing released weights")
        for name, digest in receipt["output"].items():
            check(evaluator.sha256_file(home/name) == digest, "Local asset changed: "+name)


def entrypoint(modes: tuple[str, ...], task: str | None = None) -> Path:
    """Use the extension only in groups that actually require its dispatch."""
    if any(m in PROGRESS_MODES for m in modes):
        return PROGRESS_PATH
    if any(m in RETENTION_MODES for m in modes):
        return RETENTION_PATH
    if task == "pusht":
        return RESET_PATH
    if any(m in INVERSE_MODES for m in modes):
        check(not any(m in REPLAN_MODES for m in modes), "Mixed adapter families")
        return INVERSE_PATH
    return REPLAN_PATH if any(m in REPLAN_MODES for m in modes) else EVAL_PATH


def replan_counts(row: dict, replay: dict) -> dict:
    """Separate slot processing, actual error use and any actor intervention."""
    mode = row["mode"]
    uses_error = mode not in ("replan_fixed", "replan_observed")
    slots = replay["replanned"]
    check(mode in REPLAN_MODES and len(replay["active_each_block"]) == 5, "Invalid replan mode")
    if slots:
        record = row["trace"]["plans"][1]
        check(record["uses_endpoint_error"] is uses_error and len(record["slots"]) == slots,
              "Feedback source mismatch")
    touched = replay.get("active_any_block", 0)
    check(0 <= replay["nonzero_updates"] <= touched <= slots, "Invalid intervention count")
    return {"survivors":slots, "uses_prediction_error":slots if uses_error else 0,
            "changed_first_intent":replay["nonzero_updates"], "changed_any_intent":touched,
            "changed_sent":replay["changed_executed"], "rescued":replay["rescued"],
            "harmed":replay["harmed"]}


def verify_replays(folder: Path, home: Path, modes: list[str]) -> dict:
    """Recompute paired evidence, including independent NumPy reconstructions."""
    from analysis import mqr_jepa_intact_effects as effects
    from analysis import mqr_jepa_intact_features as features
    from analysis import mqr_jepa_intact_frame as frame
    from analysis import mqr_jepa_intact_inverse as inverse
    from analysis import mqr_jepa_intact_outcomes as outcomes
    from analysis import mqr_jepa_intact_progress as progress
    from analysis import mqr_jepa_intact_replan as replan
    from analysis import mqr_jepa_intact_retention as retention
    from analysis import mqr_jepa_intact_transport as transport

    files = {"memory_effects.json":effects.report(folder), "representations.json":features.report(folder)}
    scoring = outcomes.report(folder, None)
    files[f"outcomes_{scoring['candidate']}.json"] = scoring
    counts = {}
    for prefix, compute in (("frame",frame.collect), ("transport",transport.collect),
                            ("replan",replan.report), ("inverse",inverse.collect),
                            ("retention",retention.report), ("progress",progress.report)):
        if not any(mode.startswith(prefix+"_") for mode in modes):
            continue
        records = compute(folder, home)
        files[prefix+"_replay.json"] = records
        if prefix == "replan":
            for key, cell in records.items():
                counts[key] = {mode:replan_counts(read(folder/f"{key}-{mode}.json"), replay)
                               for mode,replay in cell["draws"].items()}
    for name, data in files.items():
        check(data == read(folder/name), "Different independent replay: "+name)
    conditioned = read(folder/"action_conditioning.json")
    check(conditioned["action_audit_sha256"] == evaluator.sha256_file(folder/"summary.json")
          and conditioned["script_sha256"] == evaluator.sha256_file(ROOT/"analysis/mqr_jepa_intact_conditioning.py")
          and set(conditioned["by_draw"]) == {
              p.name.removesuffix("-identity.json") for p in folder.glob("*-s*-e*-identity.json")},
          "Conditioning report does not cover this panel")
    return {"reports_sha256":{k:evaluator.sha256_file(folder/k) for k in [*files,"action_conditioning.json"]},
            "replan_feedback":counts}


def run(folder: Path, home: Path, chosen: list[str], registration: str) -> None:
    lock = selection(folder, registration)
    d = validate_lock(lock)
    check(lock["runtime"] == environment(), "Different evaluation device")
    existing, paths = inventory(folder, lock), filenames(d)
    selected = [t for t in chosen if any(k[0] == t and f not in existing for f,k in paths.items())]
    if not selected:
        return
    verify_assets(home, selected)
    for task, train in product(selected, TRAIN):
        groups = {}
        for seed in EVAL:
            missing = tuple(k[3] for f,k in paths.items() if k[:3] == (task, train, seed) and f not in existing)
            if missing:
                groups.setdefault(missing, []).append(seed)
        for modes, draws in groups.items():
            validate_lock(lock)
            check(read(folder/"design.json") == lock, "Choice changed during evaluation")
            cmd = [sys.executable, "-u", str(entrypoint(modes, task)), "--home", str(home), "--out", str(folder),
                   "--split", "official", "--tasks", task, "--train-seeds", str(train),
                   "--eval-seeds", *map(str,draws), "--modes", *modes, "--gain", str(d["gain"]),
                   "--harmonic", str(d["harmonic"]), "--cube-workers", str(d["workers"][task])]
            for draw, mode in product(draws, modes):
                bind_cell(folder, f"official-{task}-s{train}-e{draw}-{mode}.json", registration, before=True)
            print("E1", task, train, draws, modes, flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            for seed in draws:
                base = read(folder/f"official-{task}-s{train}-e{seed}-direct.json")
                for name, key in paths.items():
                    if key[:3] != (task, train, seed):
                        continue
                    bind_cell(folder, name, registration)
                    r = read(folder/name)
                    validate_row(lock, r, key)
                    if key[3] != "direct":
                        validate_pair(base, r)


def verify(folder: Path, home: Path, registration: str) -> dict:
    lock = selection(folder, registration)
    d = validate_lock(lock)
    inventory(folder, lock, complete=True)
    verify_assets(home, list(TASKS))
    summary = audit(folder, home)
    check(summary == read(folder/"summary.json") and summary["full_released_design"]
          and summary["n_cells"] == d["expected_cells"], "Not the released E1 panel")
    main = d["candidate"]
    scores = summary["comparisons"][main]
    contrasts = {}
    for control in d["controls"]:
        pairs = [(read(folder/f"official-{t}-s{s}-e{e}-{main}.json"),
                  read(folder/f"official-{t}-s{s}-e{e}-{control}.json")) for t,s,e in product(TASKS, TRAIN, EVAL)]
        contrasts[control] = contrast(pairs)
    return {"design_sha256":registration, "requests_sha256":tree_digest(folder/"requests"),
            "summary_sha256":evaluator.sha256_file(folder/"summary.json"), "candidate":main,
            "primary":scores, "controls":contrasts, **verify_replays(folder, home, d["modes"]),
            "direct_minus_packaged_counts":summary["direct_minus_packaged_counts"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--home", type=Path, default=evaluator.DEFAULT_HOME)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--candidate", choices=tuple(MATCHED), required=True)
    freeze.add_argument("--controls", nargs="+", required=True)
    freeze.add_argument("--reason", required=True)
    freeze.add_argument("--gain", type=float, default=.5)
    freeze.add_argument("--harmonic", type=float, default=.75)
    freeze.add_argument("--cube-workers", type=int, default=1)
    launch = commands.add_parser("run")
    launch.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    for command in (launch, commands.add_parser("verify")):
        command.add_argument("--selection", required=True, help="Full digest printed by freeze")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.command == "freeze":
        spec = design(args.candidate, args.controls, args.gain, args.harmonic, args.cube_workers)
        make_lock(folder, spec, args.reason)
        print("Local design", evaluator.sha256_file(folder/"design.json"))
    elif args.command == "run":
        check(len(set(args.tasks)) == len(args.tasks), "Repeated tasks")
        with (folder/"design.json").open("rb") as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(folder, args.home.resolve(), args.tasks, args.selection)
    else:
        result = verify(folder, args.home.resolve(), args.selection)
        dest = folder/"panel.json"
        if not dest.exists():
            create(dest, result)
        check(read(dest) == result, "Inconsistent official comparison")
        print(result["candidate"], result["primary"]["counts"], result["primary"]["train_seed_delta"])


if __name__ == "__main__":
    main()
