"""Compare frozen BN alternatives at fixed image content, with no scoring labels."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_rgb_calibration as run

old, fit, storage, sha, bn = run.old, run.fit, run.storage, run.sha, run.bn
OUT, CACHE = run.OUT / "content", run.CACHE / "content"
MODES = tuple(bn.MODES)
PREVIOUS = "ab650139d311adc35e118e693019c30a192116680212f12ed18cc4580d0749d2"


def design(gpu: str) -> dict:
    files = (Path(__file__), ROOT / "analysis/mqr_jepa_rgb_reprojection.py",
             ROOT / "analysis/mqr_jepa_motion_training.py", ROOT / "analysis/mqr_jepa_motion_reference.py",
             ROOT / "analysis/mqr_jepa_observer_reference.py",
             ROOT / "test_mqr_jepa_rgb_reprojection.py", run.OUT / "checks.json",
             run.OUT / "receipts.json", old.OUT / "receipts.json", old.OUT / "scores.json")
    check(sha(old.OUT / "design.json") == PREVIOUS and read(old.OUT / "design.json") == old.design(gpu),
          "Changed reference inputs")
    spec = run.design(gpu)
    spec["code"].update({str(p.relative_to(ROOT)): sha(p) for p in files})
    return dict(source=spec, modes=list(MODES), primary="both", arms=list(old.ARMS),
                interventions=list(old.MEMORY), samples=[384, 372])


def path(w: int, name: str, mode: str, scores: bool = False) -> Path:
    return CACHE / (f"s{w}-{name}-{mode}" + ("-scores" if scores else "") + ".npz")


def project(model, h: np.ndarray, device: str) -> np.ndarray:
    """Use exactly the original inference batch boundaries."""
    check(h.ndim == 3 and h.shape[1:] == (8, 192) and len(h) and h.dtype == np.float32
          and np.isfinite(h).all() and not model.training, "Invalid CLS data")
    batches = []
    for i in range(0, len(h), old.MICRO):
        raw = torch.from_numpy(h[i:i + old.MICRO]).to(device)
        batches.append(model.projector(raw.flatten(0, 1)).reshape_as(raw).cpu().numpy())
    return np.concatenate(batches)


def consistency(data: dict, signatures: dict) -> None:
    """Lock base to the old run, and prevent predictor normalization from changing image content."""
    check(set(signatures) == set(MODES), "Incomplete normalization grid")
    for cond, sig in signatures.items():
        check(set(data) == set(sig) and ("base" != cond or sig == data), "Original forecast changed")
        for key in old.PARTS:
            feature = key + "_h"
            projection = key + "_z"
            ref = "z" if bn.MODES[cond][0] == "new_z" else "base"
            check(sig[feature] == data[feature] and sig[projection] == signatures[ref][projection],
                  "Changed H or wrong Z intervention")


def simulate(model, net, stats: dict, source: dict, plans: dict, primary: bool, mode: str) -> dict:
    """H is invariant to all changes. Future frames never enter the predictor."""
    with bn.setting(model, stats, mode):
        data = {k + "_h": source[k + "_h"] for k in old.PARTS}
        for k in old.PARTS:
            data[k + "_z"] = project(model, data[k + "_h"], fit.DEVICE)
        data.update(old.predict(model, net, data["evaluation_z"][:, 0], plans, primary, fit.DEVICE))
        x = data["evaluation_h"][:old.MICRO].copy()
        x[:, 1:] *= -1
        start = project(model, x, fit.DEVICE)[:, 0]
        b = torch.from_numpy(plans["keep"][:len(x)]).to(fit.DEVICE)
        p = net.imagine(model, torch.from_numpy(np.ascontiguousarray(start)).to(fit.DEVICE), b)
        check(np.array_equal(data["keep"][:len(x)], p.cpu().numpy())
              and all(np.isfinite(v).all() for v in data.values()), "Future image or nonfinite value")
        return data


@torch.inference_mode()
def submit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    plan, raw = old.registered(gpu)
    book = old.trained(gpu)
    if args.pilot:
        stats_manifest = run.validate(gpu, True, plan)
        samples = old.probe_inputs(raw, True)
    else:
        stats_manifest = run.approved(gpu)
        previous = old.verified(old.OUT / "receipts.json")
        spec = design(gpu)
        fit.clips.save(OUT / "design.json", spec, args.verify)
        print("Locked reprojected RGB", sha(OUT / "design.json"), flush=True)
        samples = old.probe_inputs(raw, False)
        check(previous["origins"] == plan["windows"][fit.N:] and
              previous["inputs"] == {k: {f: digest(x) for f, x in d.items()} for k, d in samples.items()},
              "Different image or command origins")
    plans = old.commands(samples["evaluation"]["command"], plan["normalization"])
    models = {}
    with sdpa_kernel_context("math"):
        for w, name in run.selected(args.pilot):
            model, net, _ = fit.restore(w, name, run.N, book, fit.DEVICE)
            before = [storage.hashes(m) for m in (model, net)]
            cell = stats_manifest["models"][str(w)][name]
            primary = name == fit.PRIMARY
            if args.pilot:
                archive = run.archive(run.roots(True)[1], w, name, cell, fit.clips.BATCH)
                stats = {k: torch.from_numpy(archive[k]) for k in run.FIELDS}
                reference = old.collect(model, net, samples, plan["normalization"], primary, fit.DEVICE)
                sig = {k: digest(v) for k, v in reference.items()}
            else:
                stats = run.moments(w, name, cell)
                sig = previous["models"][str(w)][str(run.N)][name]
                reference = storage.retrieve(old.path(w, name, run.N), sig)
            group = models.setdefault(str(w), {})[name] = {}
            for mode in MODES:
                data = simulate(model, net, stats, reference, plans, primary, mode)
                group[mode] = ({k: digest(v) for k, v in data.items()} if args.pilot else
                               storage.retain(path(w, name, mode), data, args.verify))
                check(before == [storage.hashes(m) for m in (model, net)], "Unrestored inference state")
            consistency(sig, group)
            del model, net, stats, data, reference
            gc.collect()
            torch.cuda.empty_cache()
            print("Submitted RGB projections", w, name, flush=True)
    if not args.pilot:
        check(spec == design(gpu) and stats_manifest == run.approved(gpu) and book == old.trained(gpu),
              "Changed training state")
        old.seal(OUT / "receipts.json", dict(design=sha(OUT / "design.json"), models=models), args.verify)
    print("Verified RGB projections", len(models), len(MODES), flush=True)


if __name__ == "__main__":
    submit(run.parser())
