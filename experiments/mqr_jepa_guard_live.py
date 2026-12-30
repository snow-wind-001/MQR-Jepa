"""Run the forecast guard through the unedited INTACT-JEPA Direct control loop."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import asdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, TASKS, check, check_cell, read
from analysis import mqr_jepa_reacher_native as validation
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_progress as progress
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_reacher_native as native
from mqr.jepa import forecast_controls as controls, forecast_guard as guard, intact_ring as base

ARMS = ("direct", "identity", "progress_ring", *guard.MODES, *controls.MODES)
HOME = e1.DEFAULT_HOME
OUT = native.DEV.parent
PROTOCOL = ROOT/"analysis/mqr_jepa_guard_live_protocol.md"
POOL = {"pusht": 51403, "reacher": 51407}
DRAWS = {"pusht": (36101, 36203, 36307, 36419, 36523, 36631), "reacher": (36103, 36209, 36313)}
OLD = {"pusht": 32303, "reacher": 34031}
SOURCE = {"pusht": "guarded-prefix-pusht-35101.json", "reacher": "dev-v2-reacher-400.json"}


def directory(task: str, pilot: Path | None) -> Path:
    if pilot is not None:
        check(HOME/"cache" in pilot.resolve().parents, "Keep pilots out of the new batch")
        return pilot.resolve()
    return OUT/(task+"-forecast-guard")


def held_out(task: str, lengths: np.ndarray, allowed: list, excluded: set[int],
             wiring: frozenset[int] = frozenset()) -> dict[int, dict]:
    """Use only episode lengths and previously assigned source identifiers."""
    check(lengths.ndim == 1 and len(set(allowed)) == len(allowed) and set(allowed) <= set(range(len(lengths))),
          "Invalid source pool")
    available = np.setdiff1d(allowed, sorted(excluded))
    eligible = available[lengths[available] > 25]
    chosen = np.random.default_rng(POOL[task]).choice(eligible, (len(DRAWS[task]), 100), replace=False)
    # The original metadata-only draw has already been made. Retain it
    # exactly and fail on any overlap, without drawing replacements.
    check(not wiring.intersection(chosen.ravel()), "CLEAR diagnostic in test split")
    train = np.setdiff1d(available, np.union1d(chosen.ravel(), np.asarray(sorted(wiring), dtype=np.int64)))
    check(len(train) > 0, "No action-scaling examples left")
    return {d: dict(train=train.tolist(), test=sorted(group.tolist()),
                    val=np.setdiff1d(np.arange(len(lengths)), np.union1d(train, group)).tolist())
            for d, group in zip(DRAWS[task], chosen, strict=True)}


def prepare(task: str, pilot: bool) -> tuple[dict[int, Path], dict]:
    import h5py
    import hdf5plugin  # noqa: F401
    from hashlib import sha256

    prior, reserved = e1.partitions(HOME, task, TASKS[task], 100)
    if pilot:
        manifest = (progress.manifests(HOME, prior)[OLD[task]] if task == "pusht" else
                    native.camera.split(HOME, prior))
        return {OLD[task]: manifest}, {}
    source = HOME/"cache"/SOURCE[task]
    spec = read(source)
    with h5py.File(HOME/"datasets"/(TASKS[task]+".h5")) as f:
        lengths = f["ep_len"][:].ravel().astype(np.int64)
    check(spec["dataset_name"] == TASKS[task] and len(lengths) == spec["num_episodes"]
          and sha256(lengths.tobytes()).hexdigest() == spec["episode_lengths_sha256"],
          "Changed archive or split")
    public = sorted((HOME/"CLEAR-LeWM/manifests/v0.8"/task).glob("*-n100.json"))
    check(len(public) == 6, "Need both CLEAR protocols")
    excluded = {int(i) for entries in reserved.values() for i, _ in entries}
    for f in public:
        excluded.update(row["episode_id"] for row in read(f)["pairs"])
    diagnostics = sorted((HOME/"cache").glob(f"clear-smoke-{task}-*/diagnostic.json"))
    seen = set()
    protocols = set()
    for path in diagnostics:
        item = read(path)
        check(item["task"] == task and item["split"] == "wiring_check_only" and len(item["pairs"]) == 8,
              "Bad CLEAR interface assignment")
        protocols.add(item["protocol"]["name"])
        seen.update(p["episode_id"] for p in item["pairs"])
    check(protocols == {"strict", "moderate"}, "Missing CLEAR interface assignment")
    splits = held_out(task, lengths, spec["splits"]["train"], excluded, frozenset(seen))
    manifests = {}
    for draw, split in splits.items():
        path = HOME/"cache"/f"guard-v2-{task}-{draw}.json"
        obj = dict(spec, seed=POOL[task], splits=split)
        if path.is_file():
            check(read(path) == obj, "Changed guard assignment")
        else:
            panel.create(path, obj)
        manifests[draw] = path
    return manifests, {str(k.relative_to(HOME)): e1.sha256_file(k) for k in (source, *public, *diagnostics)}


def config(mode: str, gain: float = .5, harmonic: float = .75, steer_intent: bool = True,
           steer_prediction: bool = True):
    check(steer_intent and steer_prediction and (gain, harmonic) == (.5, .75), "Changed recurrent gain")
    if mode in guard.MODES:
        return guard.GuardConfig(mode)
    if mode in controls.MODES:
        return controls.ControlConfig(mode)
    return panel.settings(mode, gain, harmonic)


def implementation() -> dict:
    names = ("analysis/mqr_jepa_guard_live.py", "analysis/mqr_jepa_reacher_sensitivity.py",
             "analysis/mqr_jepa_reacher_native.py", "analysis/mqr_jepa_block_control.py",
             "analysis/mqr_jepa_intact_recovery.py", "analysis/mqr_jepa_g2.py",
             "experiments/mqr_jepa_reacher_sensitivity.py")
    paths = (Path(__file__), PROTOCOL, *(ROOT/k for k in names))
    return dict(controls.versions(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths})


def design(task: str, pilot: bool, manifests: dict, deps: dict) -> dict:
    return dict(task=task, pilot=pilot, arms=list(ARMS), weights=[0] if pilot else list(TRAIN),
                draws=list(manifests), primary="guard_ring", n=100, dependencies=deps,
                inputs={str(d): e1.sha256_file(p) for d, p in manifests.items()},
                code=implementation(), reference=panel.sources(), runtime=panel.environment(),
                gl=native.versions() if task == "reacher" else None)


def name(task: str, w: int, draw: int, mode: str) -> str:
    return f"dev-{task}-s{w}-e{draw}-{mode}.json"


def validate(folder: Path, key: str, d: dict, weight: int, draw: int, mode: str) -> dict:
    task = d["task"]
    filename = name(task, weight, draw, mode)
    panel.bind_cell(folder, filename, key)
    row = read(folder/filename)
    check_cell(row)
    check(d["runtime"] == dict(gpu=row["physical_gpu_uuid"], render=row["render_environment"])
          and row["guard_selection"] == key and row["manifest_sha256"] == d["inputs"][str(draw)]
          and (task, weight, draw, mode, "dev", 100, "nominal") == tuple(row[k] for k in
              ("task", "train_seed", "eval_seed", "mode", "split", "n_eval", "actuator")),
          "Unexpected trial")
    expected = config(mode)
    if mode in (*guard.MODES, *controls.MODES):
        expected = asdict(expected)
    check(row["adapter"] == expected, "Wrong controller")
    if task == "reacher":
        validation.check_receipt(row)
    if mode != "direct":
        panel.validate_pair(read(folder/name(task, weight, draw, "direct")), row)
    src = HOME/"cache/upstream"/folder.name/filename.replace(".json", ".txt.json")
    check(e1.sha256_file(src) == row["upstream_sha256"] and
          read(src)["metrics"]["episode_successes"] == row["episode_successes"], "Upstream mismatch")
    return row


@contextmanager
def registered(folder: Path, key: str, d: dict, manifests: dict):
    original, writer = e1.run_cell, e1.write_json

    def dispatch(evaluator, args, task, train, draw, mode, policy, _manifest, pairs, uuid):
        check(args.split == "dev" and (task, args.n_dev, args.out) == (d["task"], 100, folder)
              and draw in manifests and train in d["weights"] and mode in ARMS, "Unregistered cell")
        filename = name(task, train, draw, mode)
        if (folder/filename).exists():
            return validate(folder, key, d, train, draw, mode)
        print("GUARD", task, train, draw, mode, flush=True)
        panel.bind_cell(folder, filename, key, before=True)
        transcript = HOME/"cache/upstream"/folder.name/(filename+".log")
        transcript.parent.mkdir(exist_ok=True, parents=True)
        raw = transcript.parent/filename.replace(".json", ".txt.json")
        check(not raw.exists(), "Unclaimed prior run")
        render = native.renderer() if task == "reacher" else nullcontext()
        factory, adapter = base.RingConfig, base.DirectRingMixin
        if mode in (*guard.MODES, *controls.MODES):
            factory = config
            adapter = guard.ForecastGuardMixin if mode in guard.MODES else controls.ForecastControlMixin
        elif mode == "progress_ring":
            factory, adapter = progress.config, progress.ProgressMixin

        def record(path, item):
            check(path == folder/filename and d["code"] == implementation(), "Wrong trial or changed code")
            if task == "reacher":
                item["native"] = dict(receipt, sources=d["gl"])
                validation.check_receipt(item)
            item.update(guard_selection=key, upstream_sha256=e1.sha256_file(raw))
            writer(path, item)

        # Install the reset wrapper inside the output recorder. Its receipt must
        # be present when record() saves data. It receives no extra task state.
        with render as receipt, patch.object(e1, "write_json", record), \
                patch.object(base, "RingConfig", factory), patch.object(base, "DirectRingMixin", adapter), \
                transcript.open("a", encoding="utf-8") as file, redirect_stdout(file):
            # reset.registered captures the current run_cell. Avoid re-entering
            # this dispatcher while passing the selected episode manifest.
            with patch.object(e1, "run_cell", original), reset.registered():
                e1.run_cell(evaluator, args, task, train, draw, mode, policy, manifests[draw], pairs, uuid)
        return validate(folder, key, d, train, draw, mode)

    with patch.object(e1, "MODES", e1.MODES+ARMS[2:]), patch.object(e1, "run_cell", dispatch):
        yield


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pilot", "freeze", "run"))
    p.add_argument("task", choices=tuple(POOL))
    p.add_argument("--pilot", type=Path)
    p.add_argument("--selection")
    args = p.parse_args()
    pilot = args.command == "pilot"
    check(pilot == (args.pilot is not None), "Pilot must have its own directory")
    folder = directory(args.task, args.pilot)
    manifests, deps = prepare(args.task, pilot)
    d = design(args.task, pilot, manifests, deps)
    if args.command == "run":
        key = args.selection or ""
    else:
        check(not folder.exists(), "Do not overwrite a design")
        panel.create(folder/"design.json", dict(design=d, created_ns=time.time_ns()))
        key = e1.sha256_file(folder/"design.json")
        print("Design", key, flush=True)
        if not pilot:
            return
    check(panel.selection(folder, key)["design"] == d, "Wrong study")
    if args.task == "reacher":
        native.backend.nvidia_card()
    argv = [__file__, "--out", str(folder), "--tasks", args.task, "--train-seeds", *map(str, d["weights"]),
            "--eval-seeds", *map(str, d["draws"]), "--modes", *ARMS]
    with registered(folder, key, d, manifests), patch.object(sys, "argv", argv):
        e1.main()
    check(panel.selection(folder, key)["design"] == design(args.task, pilot, manifests, deps), "Post-run drift")


if __name__ == "__main__":
    main()
