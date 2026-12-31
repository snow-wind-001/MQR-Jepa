"""Independently check time, motion and image provenance of the five-action memory."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_command_control as control

forecast = control.study
train, sha = forecast.train, forecast.sha
tokens, clips = forecast.history.tokens, train.old.clips


def design(gpu: str) -> dict:
    files = (Path(__file__), Path(tokens.__file__), Path(clips.__file__),
             Path(control.__file__), Path(forecast.__file__), ROOT/"analysis/mqr_jepa_command_sources_protocol.md",
             ROOT/"experiments/mqr_jepa_shape_lift.py", ROOT/"analysis/mqr_jepa_command_forecasts.py",
             ROOT/"analysis/mqr_jepa_command_control.py", ROOT/"test_mqr_jepa_command_sources.py",
             tokens.OUT, clips.OUT/"raw.json", clips.OUT/"clips.json")
    return dict(gpu=gpu, training=train.design(gpu, 0), micro=tokens.MICRO,
                files={str(p.relative_to(ROOT)):sha(p) for p in files})


def blocks(actions: np.ndarray, episode: np.ndarray, time: np.ndarray, mu: np.ndarray, sd: np.ndarray,
           starts: list, offset: np.ndarray, length: np.ndarray) -> tuple:
    """Gather requests literally from each episode, padding only the missing negative part."""
    windows = []
    for e, t in starts:
        check(0 <= e < len(offset) and 0 <= t <= length[e]-40, "Window crosses a boundary")
        before = min(t, 5)
        loc = slice(int(offset[e])+t-before, int(offset[e])+t+40)
        check(np.all(episode[loc] == e) and np.array_equal(time[loc], np.arange(t-before, t+40)),
              "Incorrect HDF5 timeline")
        raw = actions[loc]
        check(raw.shape == (before+40, 2) and not np.isinf(raw).any() and
              not np.isnan(raw[:before+35]).any(), "Missing past or transition")
        physical = np.pad(np.nan_to_num(raw), ((5-before, 0), (0, 0)))
        windows.append(((physical-mu)/sd).reshape(9, 10))
    data = np.array(windows, dtype=np.float32)
    return data[:, :-1].copy(), data[:, 1:].copy()


def checked_histories(f, plan: dict, raw: dict) -> tuple:
    ids, steps, offsets, lengths = [f[k][:].ravel().astype(np.int64)
                                  for k in ("episode_idx", "step_idx", "ep_offset", "ep_len")]
    check([digest(x) for x in (lengths, offsets, ids, steps)] == plan["metadata_sha256"],
          "Archive timeline changed")
    actions = f["action"][:]
    train_ids = np.array([e for e,_ in plan["windows"][:4096]])
    valid = np.isin(ids, train_ids) & np.isfinite(actions).all(1)
    training = actions[valid]
    mu, sd = training.mean(0), training.std(0, ddof=1)
    check(plan["normalization"] == dict(ddof=1, finite=len(training), mean=mu.tolist(),
                                        std=sd.tolist(), sha256=digest(training)), "Wrong fit normalization")
    signatures = {}
    for key, group in clips.batches():
        p, u = blocks(actions, ids, steps, mu, sd, plan["windows"][group], offsets, lengths)
        signatures[key] = {}
        for name, values in (("previous", p), ("command", u)):
            claim = raw["samples"][key][name]
            reference = clips.load(clips.CACHE/name/(key+".npy"), claim)
            check(np.array_equal(reference, values) and digest(values) == claim,
                  "Mismatched requests at "+key)
            signatures[key][name] = claim
    scalers = control.old.cached.scaling(None, control.old.frames.groups())
    return offsets, dict(batches=signatures, fit=plan["normalization"],
                         padded=sum(t < 5 for _,t in plan["windows"]),
                         control={k:np.stack([v.mean_, v.scale_]).tolist() for k,v in scalers.items()})


def pixels(f, offsets: np.ndarray, plan: dict, raw: dict, pilot: int) -> dict:
    """Check exact archive bytes once, before independently regenerating each released latent."""
    signatures = {}
    for key, group in clips.batches():
        if (pilot and key != "fit-000") or (not pilot and key.startswith("fit-")):
            continue
        claim = raw["samples"][key]["pixels"]
        images = clips.load(clips.CACHE/"pixels"/(key+".npy"), claim)
        for i,(e,t) in enumerate(plan["windows"][group]):
            first = int(offsets[e])+t
            for j in range(8):
                check(np.array_equal(images[i, j], f["pixels"][first+5*j]),
                      "Archive RGB changed "+key)
        signatures[key] = claim
        print("Checked archived RGB", key, flush=True)
    return signatures


def encode(w: int, panel: dict, signatures: dict, pre, processor) -> dict:
    model = train.fit.checkpoint(w, panel)
    check(tokens.MICRO == 4, "Unexpected encoder dimensions")
    result = {}
    for key, checksum in signatures.items():
        frames = clips.load(clips.CACHE/"pixels"/(key+".npy"), checksum)
        expected = panel["samples"][key]
        by_name = {}
        for k in ("cls", "original"):
            by_name[k] = clips.load(clips.CACHE/str(w)/k/(key+".npy"), expected[k])
        for i in range(0, len(frames), 4):
            frames8 = tokens.images(frames[i:i+4], pre, processor).to(train.fit.DEVICE)
            actual = tokens.encode(model, frames8)
            for k, values in zip(("cls", "original"), actual, strict=True):
                check(np.array_equal(by_name[k][i:i+4], values), "Changed image representation")
        result[key] = dict(n=len(frames), **{k:digest(x) for k,x in by_name.items()})
        print("Rebuilt archive representations", w, key, flush=True)
    return result


@torch.inference_mode()
def audit(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    gpu = train.fit.bind()
    from sdpa_policy import sdpa_kernel_context

    spec = design(gpu)
    source, raw, plan = forecast.history.training()
    with h5py.File(clips.SOURCE, "r", rdcc_nbytes=96*2**20) as archive:
        offsets, prior = checked_histories(archive, plan, raw)
        images = pixels(archive, offsets, plan, raw, args.pilot)
    pre, processor = tokens.preprocess()
    output = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            output[str(w)] = encode(w, source["weights"][str(w)], images, pre, processor)
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == design(gpu), "Changed source verification")
    root, _ = train.paths(args.pilot)
    train.rgb.seal(root/"sources.json", dict(design=spec, pixels=images, pilot=args.pilot,
                   history=prior, projections=output), args.verify)
    print("Verified command sources", len(images), len(output), flush=True)


def confirm(verify: bool) -> None:
    gpu = train.fit.bind()
    root = train.OUT
    sources = train.rgb.verified(root/"sources.json")
    check(sources["design"] == design(gpu) and not sources["pilot"], "Source checks changed")
    inventory, _, plan = forecast.history.training()
    run = root/"forecasts"
    physical = root/"control"
    check(forecast.approved(gpu, 0) and read(run/"design.json") == forecast.design(gpu, 0) and
          read(physical/"design.json") == control.design(gpu, 0, control.old.frames.groups(), plan["windows"]),
          "Different execution designs")
    results = {}
    for name, folder, report, field in (("forecasts", run, "scores", "receipt"),
                                        ("control", physical, "outcomes", "input")):
        submitted = train.rgb.verified(folder/"receipts.json")
        claimed = train.rgb.verified(folder/(report+".json"))
        check(submitted["design"] == sha(folder/"design.json") and
              claimed[field] == sha(folder/"receipts.json"), "Changed submission")
        results[name] = sha(folder/(report+".json"))
        if name == "forecasts":
            for w in TRAIN:
                x = train.fit.features(w, "evaluation", inventory["weights"][str(w)],
                                       read(clips.OUT/"raw.json"))
                check({k:digest(t.numpy()) for k,t in x.items()} == submitted["inputs"][str(w)],
                      "A forecast used different inputs")
        else:
            table = control.old.frames.groups()
            for key, cell in submitted["cells"].items():
                check(cell["scale"] == sources["history"]["control"][table[key]["panel"]],
                      "Changed evaluation scale")
    train.rgb.seal(root/"confirmation.json", dict(source=sha(root/"sources.json"), **results), verify)
    print("Verified archived command sources and both endpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    check(args.pilot >= 0 and not (args.pilot and args.confirm), "Invalid source mode")
    if args.confirm:
        confirm(args.verify)
    else:
        audit(args)
