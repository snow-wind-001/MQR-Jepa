"""Encode training-only physical branches and frozen open-loop forecasts in public JEPA space."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intervention_physics as physical
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_motion_twins as paired

study, fit, sha, clips = physical.study, paired.fit, paired.sha, paired.clips
OUT, CACHE = study.OUT, study.CACHE


def configuration(gpu: str, pilot: bool) -> tuple:
    inventory = read(fit.tokens.OUT)
    stream = None if pilot else physical.training()
    check(inventory["gpu"] == gpu and inventory["raw"] == study.twins.SOURCE and paired.MICRO == 16,
          "Changed published features")
    files = [Path(__file__), Path(paired.__file__), Path(paired.train.__file__),
             ROOT/"analysis/mqr_jepa_intervention_tokens.py", ROOT/"test_mqr_jepa_intervention_tokens.py",
             ROOT/"analysis/mqr_jepa_intervention_tokens_protocol.md", fit.tokens.OUT]
    if not pilot:
        files.extend((OUT/"physics.json", OUT/"replay.json"))
    config = dict(gpu=gpu, code={**fit.sources(), **{str(p.relative_to(ROOT)): sha(p) for p in files}},
                  physics=study.design(), micro=16, origins=study.origins(pilot))
    return inventory, stream, config


def batches(stream: dict | None):
    """Expose only rendered bytes and 25 physical commands from the fitting simulations."""
    if stream is None:
        import h5py
        import hdf5plugin  # noqa: F401

        with h5py.File(clips.SOURCE, "r", swmr=True) as f:
            s, u, _ = physical.inputs(f, study.origins(True))
        example = study.twins.simulate(s, u, study.SEED - 60791)
        yield 0, example["pixels"], example["actions"]
        return
    for start in range(0, study.COUNT, study.WIDTH):
        meta = stream["shards"][str(start)]["rows"]
        folder = CACHE/"physics"/str(start)
        yield start, clips.load(folder/"pixels.npy", meta["pixels"]), clips.load(folder/"actions.npy", meta["actions"])


def normalize(actions: np.ndarray, normalization: dict) -> np.ndarray:
    if (actions.ndim != 4 or actions.shape[1:] != (4, 25, 2) or actions.dtype != np.float32
            or not np.isfinite(actions).all()):
        raise ValueError("Expected four matched physical branches")
    a, b = [np.asarray(normalization[k], dtype=np.float32) for k in ("mean", "std")]
    if a.shape != (2,) or b.shape != (2,) or not np.isfinite([a, b]).all() or np.any(b <= 0.):
        raise ValueError("Wrong physical action calibration")
    return ((actions - a) / b).reshape(len(actions), 4, 5, 10)


def validate(data: dict, n: int) -> None:
    shapes = dict(start=(n, 4, 192), commands=(n, 4, 5, 10), frozen=(n, 4, 5, 192),
                  truth=(n, 4, 6, 192))
    check(set(data) == set(shapes) and n > 0 and not n % 2 and
          all(data[k].shape == shape and data[k].dtype == np.float32 and np.isfinite(data[k]).all()
              for k, shape in shapes.items()), "Invalid paired training features")
    z, u, y, r = (data[k] for k in ("start", "commands", "frozen", "truth"))
    paired_start, crossed = paired.inputs(z[:, 0], u[:, 0])
    check(np.array_equal(z, paired_start) and np.array_equal(u, crossed), "Unmatched command or image")
    check(np.array_equal(y[:, ::2, 0], y[:, 1::2, 0]) and np.array_equal(r[:, ::2, :2], r[:, 1::2, :2])
          and np.array_equal(r[:, :2, 0], r[np.arange(n) ^ 1, 2:, 0]), "Inconsistent causal prefix")


@torch.inference_mode()
def nominal(model, start: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Use only z0 and the specified order of outgoing commands."""
    z, a = [torch.from_numpy(x).to(fit.DEVICE).flatten(0, 1) for x in (start, u)]
    parts = [paired.train.original_roll(model, z[i:i+16], a[i:i+16]).cpu().numpy()
             for i in range(0, len(z), 16)]
    return np.concatenate(parts).reshape(len(start), 4, 5, 192)


@torch.inference_mode()
def extract(model, w: int, panel: dict, stream, pilot: bool) -> dict:
    n = 4 if pilot else study.COUNT
    plan, raw = study.twins.manifests()
    original = fit.features(w, "fit", panel, raw, pilot)
    z, u = paired.inputs(original["original"][:n, 0].numpy(), original["command"][:n, :5].numpy())
    y = nominal(model, z, u)
    pre, processor = fit.tokens.preprocess()
    truth = []
    for i, pixels, actions in batches(stream):
        check(np.array_equal(u[i:i+len(actions)], normalize(actions, plan["normalization"])),
              "Changed model actions")
        truth.append(paired.encode(model, pixels, pre, processor))
        if not i % 256:
            print("Submitted order targets", w, i, flush=True)
    result = dict(start=z, commands=u, frozen=y, truth=np.concatenate(truth))
    validate(result, n)
    return result


def options(description: str):
    p = argparse.ArgumentParser(description=description)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    return p.parse_args()


def collect(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    inventory, stream, config = configuration(gpu, args.pilot)
    if not args.pilot:
        clips.save(OUT/"tokens_design.json", config, args.verify)
    report = dict(design=config, weights={})
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            before = fit.hashes(model)
            arrays = extract(model, w, panel, stream, args.pilot)
            check(before == fit.hashes(model), "Model changed during encoding")
            if not args.pilot:
                report["weights"][str(w)] = fit.retain(CACHE/f"tokens-{w}.npz", arrays, args.verify)
            del model, arrays
            torch.cuda.empty_cache()
    check(config == configuration(gpu, args.pilot)[2], "Frozen source changed")
    if not args.pilot:
        path = OUT/"tokens.json"
        clips.save(path, report, args.verify)
        if args.verify:
            clips.save(OUT/"tokens.verified.json", dict(record=sha(path)), False)
    print("Verified training order targets", len(config["origins"]), flush=True)


if __name__ == "__main__":
    collect(options(__doc__))
