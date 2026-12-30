"""Submit one forecast per arm and action sequence without access to paired test labels."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intervention_training as training
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_motion_twins as paired

run, fit, sha, clips = training.run, paired.fit, paired.sha, paired.clips
OUT, CACHE = run.OUT/"evaluation", run.CACHE/"evaluation"
METHODS = ("frozen", *run.RECIPES, "scale", "ring_reset", "ring_swap", "ring_cut", "ring_off")


def design(gpu: str) -> dict:
    paths = (Path(__file__), Path(training.__file__), run.TRAINING, training.REPORT, Path(paired.__file__),
             ROOT/"analysis/mqr_jepa_intervention_eval.py", ROOT/"analysis/mqr_jepa_twins_scores.py",
             ROOT/"analysis/mqr_jepa_predictor_content.py", ROOT/"analysis/mqr_jepa_predictor_forecasts.py",
             ROOT/"analysis/mqr_jepa_intervention_eval_protocol.md", ROOT/"test_mqr_jepa_intervention_eval.py")
    return dict(training=run.design(gpu), dependencies={str(f.relative_to(ROOT)): sha(f) for f in paths},
                primary=run.PRIMARY, methods=list(METHODS), micro=16)


def predictors(w: int, panel: dict, pilot: bool) -> tuple[np.ndarray, np.ndarray]:
    """Memory-map the old files and copy only the starting latent and commands through t25.

    The independent audit checks the signed full arrays after all predictions have been made.
    """
    z, u = [], []
    prefix = "fit-" if pilot else "evaluation-"
    for k, _ in clips.batches():
        if not k.startswith(prefix):
            continue
        check(k in panel["samples"], "Missing original observations")
        z.append(np.load(clips.CACHE/str(w)/"original"/(k+".npy"), mmap_mode="r", allow_pickle=False)[:, 0].copy())
        u.append(np.load(clips.CACHE/"command"/(k+".npy"), mmap_mode="r", allow_pickle=False)[:, :5].copy())
        if pilot:
            break
    check(sum(len(v) for v in z) == (64 if pilot else 372), "Wrong source count")
    return paired.inputs(np.concatenate(z), np.concatenate(u))


def validate(data: dict) -> None:
    check(set(data) == set(METHODS), "Missing comparison")
    shape = data["frozen"].shape
    check(len(shape) == 4 and shape[1:] == (4, 5, 192) and 0 < shape[0] and shape[0] % 2 == 0,
          "Incomplete matching")
    for name, y in data.items():
        check(y.shape == shape and y.dtype == np.float32 and np.isfinite(y).all()
              and np.array_equal(y[:, ::2, 0], y[:, 1::2, 0]), "Inconsistent prefix in " + name)
    check(np.array_equal(data["frozen"], data["ring_off"])
          and np.array_equal(data["ring"], data["ring_cut"])
          and np.array_equal(data["ring"][:, :, :2], data["ring_swap"][:, :, :2])
          and np.array_equal(data["ring"][:, :, 0], data["ring_reset"][:, :, 0]),
          "Invalid effect of changing the write history")


def variant(k: str) -> tuple[str, str]:
    if k in run.RECIPES:
        return k, "keep"
    if k in METHODS and k.startswith("ring_"):
        return "ring", k[5:]
    raise ValueError("Unrecognized neural correction")


@torch.inference_mode()
def forecasts(model, w: int, trained: dict, z: np.ndarray, u: np.ndarray) -> dict:
    """Use frozen nominal rollouts and single-trajectory updates, no cross-branch forward."""
    nominal = run.checked.run.nominal(model, z, u)
    data = dict(frozen=nominal)
    start, path, action = [torch.from_numpy(v).to(fit.DEVICE).flatten(0, 1) for v in (z, nominal, u)]
    beta = torch.tensor(trained["weights"][str(w)]["beta"], device=fit.DEVICE, dtype=torch.double)
    for key in METHODS[1:]:
        if key == "scale":
            result = run.memory.rescale(start, path, beta)
        else:
            name, mode = variant(key)
            net = training.restore(w, name, trained, fit.DEVICE)
            before = fit.hashes(net)
            parts = []
            for i in range(0, len(path), 16):
                section = slice(i, i+16)
                parts.append(net(start[section], path[section], action[section], mode).prediction)
            result = torch.cat(parts)
            check(before == fit.hashes(net), "Evaluation changed the calibration")
            del net
        data[key] = result.reshape(nominal.shape).cpu().numpy()
    validate(data)
    return data


def submit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    config = design(gpu)
    inventory = read(fit.tokens.OUT)
    trained = training.verified(gpu)
    proof = dict(design=config, weights={})
    if not args.pilot:
        clips.save(OUT/"design.json", config, args.verify)
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            old = fit.hashes(model)
            z, u = predictors(w, panel, args.pilot)
            result = forecasts(model, w, trained, z, u)
            check(old == fit.hashes(model), "Base model changed")
            if not args.pilot:
                proof["weights"][str(w)] = fit.retain(CACHE/f"output-{w}.npz",
                                                        dict(start=z, commands=u, **result), args.verify)
            print("Submitted calibrated effects", w, len(result), flush=True)
            del model, result
            torch.cuda.empty_cache()
    check(config == design(gpu) and trained == training.verified(gpu), "Changed training source")
    if not args.pilot:
        path = OUT/"forecasts.json"
        clips.save(path, proof, args.verify)
        if args.verify:
            clips.save(OUT/"forecasts.verified.json", dict(record=sha(path)), False)
    print("Verified calibrated predictions", len(METHODS), flush=True)


if __name__ == "__main__":
    submit(run.options(__doc__))
