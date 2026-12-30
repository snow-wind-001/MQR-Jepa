"""Frozen E1 Reacher calls with a per-slot 768-byte initial image record."""
from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_control as camera
from analysis.mqr_jepa_intact_audit import check, check_cell, digest, paired, read
from experiments import mqr_jepa_reacher_sensitivity as original
from mqr.jepa import intact_ring, reacher_control as local, sensor_memory as sensor
from mqr.jepa.intact_ring import RingConfig
from mqr.jepa.intact_progress import ProgressConfig, ProgressMixin

e1, panel, native, HOME = original.e1, original.panel, original.native, original.HOME
PROTOCOL = ROOT/"analysis/mqr_jepa_sensor_memory_protocol.md"
OUT = original.MESA.parent/"reacher_sensor"
REFERENCES = {"mesa": original.MESA, "nvidia": original.DEST}
PATHS = {f"sensor_{m}": "progress_"+m for m in ("ring", "swap", "sum", "last")}
ARMS = ("direct", "identity", "sensor_dct", "sensor_flat", "sensor_negative", "sensor_local", *PATHS)


@dataclass(frozen=True)
class Setting:
    mode: str
    gain: float = .5
    harmonic: float = .75
    steer_intent: bool = True
    steer_prediction: bool = True

    def __post_init__(self):
        check(self.mode in ARMS[2:] and self.gain == .5 and self.harmonic == .75
              and self.steer_intent and self.steer_prediction, "Unregistered camera treatment")


def files() -> dict:
    paths = (Path(__file__), Path(sensor.__file__), Path(local.__file__), Path(camera.__file__),
             Path(original.__file__), Path(panel.__file__), PROTOCOL, ROOT/"test_mqr_jepa_sensor_memory.py",
             ROOT/"analysis/mqr_jepa_sensor_memory.py", ROOT/"analysis/mqr_jepa_reacher_sensitivity.py",
             ROOT/"analysis/mqr_jepa_intact_progress.py", ROOT/"analysis/mqr_jepa_intact_outcomes.py",
             ROOT/"analysis/mqr_jepa_intact_audit.py")
    return {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}


def design(backend: str, pilot: bool) -> dict:
    parent = original.layout(pilot)
    env = panel.environment()
    expected = "3" if backend == "nvidia" else "4"
    check(env["render"]["MUJOCO_EGL_DEVICE_ID"] == expected, "Unexpected EGL selection")
    device = native.backend.nvidia_card() if backend == "nvidia" else None
    return dict(backend=backend, runtime=env, code=files(), native=native.versions(), device=device,
                model=e1.runtime_hashes(), arms=list(ARMS), task="reacher", split=parent["split"],
                n=parent["n_eval"], draws=parent["eval_seeds"], weights=parent["train_seeds"],
                parent=e1.sha256_file(REFERENCES[backend]/"design.json"), paths=PATHS,
                controls={k: asdict(ProgressConfig(v)) for k, v in PATHS.items()})


def modes(arm: str) -> tuple[str, str | None]:
    check(arm in ARMS, "Unknown arm")
    if arm in PATHS:
        return "dct", PATHS[arm]
    if arm.startswith("sensor_"):
        return arm[7:], None
    return "raw", None


def history(instrument, arm: str):
    view, path = modes(arm)

    def build(upstream, config, trace):
        if path is not None:
            with patch.object(intact_ring, "DirectRingMixin", ProgressMixin):
                parent = instrument(upstream, ProgressConfig(path), trace)
        else:
            parent = instrument(upstream, None if arm == "direct" else RingConfig("identity"), trace)
        trace["camera"] = []

        class SensorHistory(parent):
            saved = None

            def get_action(self, info_dict, **kwargs):
                t = self.t
                if t in (0, 25):
                    dead = np.asarray(info_dict.get("terminated", np.zeros(len(self.history))), dtype=bool)
                    indices = np.flatnonzero(~dead.reshape(-1)).tolist()
                    image = np.asarray(info_dict["pixels"])
                    check(image.shape == (len(self.history), 1, 224, 224, 3) and image.dtype == np.uint8,
                          "Changed sensor interface")
                    rgb = image[indices, -1]
                    new, fields, stored = rgb, None, 0
                    start = time.perf_counter_ns()
                    if not t:
                        check(len(indices) == len(image), "Inactive initial slot")
                        if view == "local":
                            self.saved = rgb.copy()
                            stored = self.saved.nbytes
                        elif view in sensor.MODES:
                            self.saved = sensor.SensorMemory.store(rgb)
                            stored = self.saved.samples.nbytes
                    elif view != "raw":
                        if view == "local":
                            new, _ = local.local_frame(self.saved[indices], rgb)
                        else:
                            new, fields = self.saved.select(indices).correct(rgb, view)
                        self.saved = None
                        replaced = image.copy()
                        replaced[indices, -1] = new
                        info_dict = dict(info_dict, pixels=replaced)
                    elapsed = time.perf_counter_ns()-start
                    changed = (new != rgb).any(axis=(1, 2, 3))
                    record = dict(t=t, slots=indices, raw=digest(rgb), final=digest(new), bytes=stored,
                                  elapsed_ns=elapsed, fields=fields, modified=changed.tolist())
                    if arm == "direct":
                        record["observed"] = e1.packed_array(rgb)
                    trace["camera"].append(record)
                action = super().get_action(info_dict, **kwargs)
                if t in (0, 25):
                    check(self.live == indices, "Different live slot at solve")
                    if arm not in ("direct", "identity") and path is None:
                        values, = trace.pop("_latents")
                        trace.setdefault("control_latents", []).append(
                            e1.packed_array(torch.stack(values, 1).float().cpu().numpy()))
                        if t:
                            trace["plans"][1].update(online_updates=len(indices),
                                                     nonzero_updates=int(changed.sum()))
                return action
        return SensorHistory
    return build


def filename(d: dict, w: int, draw: int, mode: str) -> str:
    return f"{d['split']}-reacher-s{w}-e{draw}-{mode}.json"


def validate(folder: Path, sha: str, d: dict, w: int, draw: int, arm: str) -> dict:
    name = filename(d, w, draw, arm)
    panel.bind_cell(folder, name, sha)
    row = read(folder/name)
    check_cell(row)
    raw = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
    upstream = read(raw)
    check(row["selection"] == sha and row["upstream_sha256"] == e1.sha256_file(raw)
          and (w, draw, arm, d["split"], d["n"], "reacher") == tuple(row[k] for k in
              ("train_seed", "eval_seed", "mode", "split", "n_eval", "task"))
          and row["episode_successes"] == upstream["metrics"]["episode_successes"]
          and row["starts"] == [list(a) for a in zip(upstream["eval_episodes"], upstream["eval_start_steps"], strict=True)]
          and d["runtime"] == dict(gpu=row["physical_gpu_uuid"], render=row["render_environment"]),
          "Unexpected sensor cell or environment")
    if d["backend"] == "nvidia":
        original.validation.check_receipt(row)
    if arm != "direct":
        ref = read(folder/filename(d, w, draw, "direct"))
        if arm == "identity":
            paired(ref, row)
        else:
            check(row["adapter"] == asdict(Setting(arm)), "Different intervention")
            camera.camera_pair(ref, row)
    elif d["split"] == "official":
        ref = read(REFERENCES[d["backend"]]/name)
        # The Direct-to-adapter comparator expects a nonempty adapter record.
        # Here both original runs have no adapter at all.
        check(all(ref[k] == row[k] for k in ("starts", "checkpoint", "sdpa", "action_history",
                  "statistics", "evaluation_config", "runtime_source_sha256", "contract",
                  "physical_gpu_uuid", "render_environment", "environment_seeds", "versions"))
              and all(ref["trace"][k] == row["trace"][k] for k in
                  ("initial_history_sha256", "action_statistics_sha256", "module_inputs",
                   "solver_calls", "all_actions_sha256", "live_steps"))
              and ref["episode_successes"] == row["episode_successes"], "Direct failed replication")
    return row


def run(folder: Path, sha: str, d: dict) -> None:
    actual = e1.run_cell
    panel.verify_assets(HOME, ["reacher"])

    def invoke(evaluator, args, task, w, draw, arm, *rest):
        check(folder == args.out and task == "reacher" and w in d["weights"] and draw in d["draws"]
              and arm in ARMS and args.split == d["split"], "Unregistered call")
        name = filename(d, w, draw, arm)
        if (folder/name).exists():
            return validate(folder, sha, d, w, draw, arm)
        panel.bind_cell(folder, name, sha, before=True)
        raw = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
        check(not raw.exists(), "Upstream response already exists")
        render = native.renderer() if d["backend"] == "nvidia" else nullcontext()
        print("Sensor live", d["backend"], w, draw, arm, flush=True)
        log = HOME/"log"/(folder.name+"-"+name+f"-{time.time_ns()}.txt")
        with render as receipt:
            def write(file, row):
                check(file == folder/name and files() == d["code"], "Unexpected camera output")
                row.update(selection=sha, upstream_sha256=e1.sha256_file(raw))
                if receipt is not None:
                    row["native"] = dict(receipt, sources=d["native"])
                panel.create(file, row)

            adapter = RingConfig if arm in ("direct", "identity") else Setting
            with log.open("x") as transcript, redirect_stdout(transcript), patch.object(e1, "write_json", write), \
                    patch.object(e1, "instrumented_history", history(e1.instrumented_history, arm)), \
                    patch.object(intact_ring, "RingConfig", adapter):
                actual(evaluator, args, task, w, draw, arm, *rest)
        return validate(folder, sha, d, w, draw, arm)

    argv = [__file__, "--out", str(folder), "--split", d["split"], "--tasks", "reacher",
            "--train-seeds", *map(str, d["weights"]), "--eval-seeds", *map(str, d["draws"]),
            "--n-dev", str(d["n"]), "--modes", *ARMS]
    with patch.object(e1, "run_cell", invoke), patch.object(e1, "MODES", ARMS), patch.object(sys, "argv", argv):
        e1.main()


def location(backend: str, pilot: Path | None) -> Path:
    if not pilot:
        return OUT/("sensor-"+backend)
    folder = pilot.resolve()
    check(HOME/"cache" in folder.parents, "Separate wiring directory required")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "freeze", "run"))
    parser.add_argument("backend", choices=REFERENCES)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--selection")
    args = parser.parse_args()
    check((args.command == "pilot") == bool(args.pilot) and (args.command == "run") == bool(args.selection),
          "Wrong request")
    folder = location(args.backend, args.pilot)
    d = design(args.backend, bool(args.pilot))
    if args.command != "run":
        check(not folder.exists(), "Keep all earlier trials")
        panel.create(folder/"design.json", dict(design=d, created_ns=time.time_ns()))
        sha = e1.sha256_file(folder/"design.json")
        print("Selection", sha, flush=True)
        if args.command == "freeze":
            sys.exit(0)
    else:
        sha = args.selection
    check(panel.selection(folder, sha)["design"] == d, "Changed sensor specification")
    run(folder, sha, d)
    check(design(args.backend, bool(args.pilot)) == d, "Changed components during execution")
    print("Completed sensor", args.backend)
