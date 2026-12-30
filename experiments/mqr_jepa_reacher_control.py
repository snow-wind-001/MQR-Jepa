"""Run unmodified E1 Reacher physics with a t=25 current-camera intervention."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_calibration as calibration
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from mqr.jepa import intact_ring as base
from mqr.jepa import reacher_control as camera
from mqr.jepa.intact_progress import ProgressConfig, ProgressMixin
from mqr.jepa.intact_ring import RingConfig

DRAW = 34031
ARMS = ("direct", "identity", *camera.MODES)
OUTPUT = calibration.study.DEV/"reacher-control"
PROTOCOL = ROOT/"analysis/mqr_jepa_reacher_control_protocol.md"


def versions() -> dict:
    files = (Path(__file__), Path(camera.__file__), Path(calibration.__file__), calibration.OUTPUT,
             calibration.study.OUTPUT, Path(calibration.memory.__file__), PROTOCOL, ROOT/"mqr/jepa/intact_progress.py")
    return {str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files}


def split(home: Path, prior: Path) -> Path:
    """Draw independent trajectories without changing the original development scaler."""
    reference = read(prior)
    pool = reference["splits"]
    tests = read(calibration.study.OUTPUT)
    existing = read(calibration.study.DEV/"reacher-preflight-nominal/dev-reacher-s3072-e32171-direct.json")
    check(reference["seed"] == 51211 and len(pool["test"]) == 400 and existing["n_eval"] == 100
          and e1.sha256_file(prior) == tests["sources"]["manifest"] == existing["manifest_sha256"],
          "Changed original partition")
    public = home/"CLEAR-LeWM/manifests/v0.8/reacher"
    used = {e for e, _ in existing["starts"]+tests["held_out_starts"]+tests["calibration"]}
    for name, expected in tests["sources"]["public"].items():
        check(e1.sha256_file(public/name) == expected, "Wrong public sources")
        used.update(r["episode_id"] for r in read(public/name)["pairs"])
    ids = sorted(set(pool["test"])-used)
    draw = sorted(np.random.default_rng(51307).choice(ids, 100, replace=False).tolist())
    remaining = sorted(set(pool["val"]+pool["test"])-set(draw))
    spec = dict(reference, seed=51307, splits=dict(train=pool["train"], val=remaining, test=draw))
    path = home/"cache/reacher-views-34031.json"
    if path.exists():
        check(read(path) == spec, "Changed development sample")
    else:
        e1.write_json(path, spec)
    return path


@dataclass(frozen=True)
class CameraConfig:
    mode: str
    gain: float = .5
    harmonic: float = .75
    steer_intent: bool = True
    steer_prediction: bool = True
    sources: dict = field(default_factory=versions)

    def __post_init__(self):
        check(self.mode in camera.MODES and self.gain == .5 and self.harmonic == .75
              and self.steer_intent and self.steer_prediction, "Unplanned controller")


def history_adapter(instrument, mode: str, train: int):
    view, path = camera.intervention(mode)

    def factory(upstream, cfg, trace):
        if path:
            with patch.object(base, "DirectRingMixin", ProgressMixin):
                parent = instrument(upstream, ProgressConfig(path), trace)
        else:
            parent = instrument(upstream, None if mode == "direct" else RingConfig("identity"), trace)
        fixed = calibration.get(train, view) if view in ("spatial", *camera.RIGID) else None
        trace["camera"] = []

        class ReacherHistory(parent):
            def __init__(self, policy, initial_history):
                super().__init__(policy, initial_history)
                self.initial = None
                if view in camera.RIGID:
                    model = policy.solver.model
                    original = model.encode

                    def transform(info):
                        active = self.t == 25 and "action" in info
                        result = original(info)
                        if active:
                            check("before" not in trace and result["emb"].shape[1] == 1,
                                  "Expected one local camera embedding")
                            x = result["emb"]
                            before = x[:, -1].detach().cpu().numpy()
                            after = fixed.apply(before).astype(np.float32)
                            trace["before"] = e1.packed_array(before)
                            trace["after"] = e1.packed_array(after)
                            result["emb"] = torch.from_numpy(after).to(x)[:, None]
                        return result

                    model.encode = transform

            def get_action(self, info_dict, **kwargs):
                t = self.t
                if t in (0, 25):
                    pixels = np.asarray(info_dict["pixels"])
                    check(pixels.shape == (len(self.history), 1, 224, 224, 3) and pixels.dtype == np.uint8,
                          "Different image interface")
                    dead = np.asarray(info_dict.get("terminated", np.zeros(len(self.history))), dtype=bool)
                    slots = np.flatnonzero(~dead.reshape(-1))
                    current = pixels[slots, -1]
                    if not t:
                        check(len(slots) == len(pixels), "Initial batch contains stopped environments")
                        if view in ("stale", "local"):
                            self.initial = current.copy()
                        final = current
                    else:
                        final = camera.correct(view, current, initial=None if self.initial is None else self.initial[slots],
                                               field=fixed if view == "spatial" else None)
                        self.initial = None
                        if final is not current:
                            adjusted = pixels.copy()
                            adjusted[slots, -1] = final
                            info_dict = dict(info_dict, pixels=adjusted)
                    snap = dict(t=t, slots=slots.tolist(), raw=digest(current), final=digest(final))
                    if mode == "direct":
                        snap["observed"] = e1.packed_array(current)
                    trace["camera"].append(snap)
                command = super().get_action(info_dict, **kwargs)
                if t in (0, 25):
                    check(self.live == snap["slots"], "Wrong live history")
                    if mode not in ("direct", "identity") and not path:
                        values, = trace.pop("_latents")
                        trace.setdefault("control_latents", []).append(
                            e1.packed_array(torch.stack(values, 1).float().cpu().numpy()))
                        if t:
                            changed = ((calibration.decode(trace["before"]) != calibration.decode(trace["after"])).any(1)
                                       if view in camera.RIGID else (final != current).any((1, 2, 3)))
                            trace["plans"][1].update(online_updates=len(slots), nonzero_updates=int(changed.sum()))
                return command

        return ReacherHistory
    return factory


@contextmanager
def registered(smoke: bool):
    original, initial = e1.run_cell, versions()

    def run(evaluator, args, task, train, seed, mode, policy, manifest, pairs, uuid):
        check(task == "reacher" and args.split == "dev" and args.actuator == "nominal" and mode in ARMS
              and train in ((3072,) if smoke else e1.TRAINING_SEEDS) and seed == (32171 if smoke else DRAW)
              and args.n_dev == (12 if smoke else 100) and versions() == initial, "Unexpected evaluation")
        if not smoke:
            manifest = split(args.home, manifest)
        path = args.out/f"dev-reacher-s{train}-e{seed}-{mode}.json"
        if path.exists():
            row = read(path)
            check((task, mode, train, seed, args.n_dev) == tuple(row[k] for k in
                  ("task", "mode", "train_seed", "eval_seed", "n_eval"))
                  and row["manifest_sha256"] == e1.sha256_file(manifest)
                  and row["script_sha256"] == e1.sha256_file(Path(e1.__file__))
                  and "camera" in row["trace"]
                  and (mode not in camera.MODES or row["adapter"] == asdict(CameraConfig(mode))),
                  "Different partial record")
            return row
        print("CAMERA", train, seed, mode, flush=True)
        history = history_adapter(e1.instrumented_history, mode, train)
        with patch.object(e1, "instrumented_history", history), \
                patch.object(base, "RingConfig", CameraConfig if mode in camera.MODES else RingConfig):
            record = original(evaluator, args, task, train, seed, mode, policy, manifest, pairs, uuid)
        check(versions() == initial, "Changed camera method during the run")
        return record

    with patch.object(e1, "MODES", e1.MODES + camera.MODES), patch.object(e1, "run_cell", run):
        yield


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--train", choices=e1.TRAINING_SEEDS, type=int)
    args = p.parse_args()
    smoke = args.smoke is not None
    check(not smoke or (args.smoke.resolve() != OUTPUT and args.train is None), "Separate diagnostics")
    weights = [3072] if smoke else (e1.TRAINING_SEEDS if args.train is None else [args.train])
    argv = [__file__, "--tasks", "reacher", "--train-seeds", *map(str, weights), "--eval-seeds",
            str(32171 if smoke else DRAW), "--n-dev", "12" if smoke else "100", "--modes", *ARMS,
            "--out", str(args.smoke or OUTPUT)]
    with registered(smoke), patch.object(sys, "argv", argv):
        e1.main()


if __name__ == "__main__":
    main()
