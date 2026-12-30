"""Reconstruct every frozen training feature from the previous training-only inputs."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intervention_tokens as run

OUT, CACHE, sha, fit = run.OUT, run.CACHE, run.sha, run.fit


def record(config: dict) -> dict:
    path = OUT/"tokens.json"
    info = read(path)
    check(read(OUT/"tokens.verified.json") == dict(record=sha(path)) and
          info["design"] == read(OUT/"tokens_design.json") == config
          and set(info["weights"]) == set(map(str, TRAIN)), "Incomplete frozen inputs")
    return info


def training(gpu: str) -> dict:
    receipt = record(run.configuration(gpu, False)[2])
    path = OUT/"tokens_replay.json"
    report = read(path)
    check(read(OUT/"tokens_replay.verified.json") == dict(record=sha(path))
          and report["record"] == sha(OUT/"tokens.json") and report["weights"] == receipt["weights"],
          "Missing independent verification")
    return receipt


def inputs(w: int, manifest: dict) -> dict:
    values = fit.retrieve(CACHE/f"tokens-{w}.npz", manifest["weights"][str(w)])
    run.validate(values, 4096)
    return values


@torch.no_grad()
def rebuild(model, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Recompute the causal three-block window directly, bypassing rollout_one_step."""
    start, command = [torch.as_tensor(a, device=fit.DEVICE).flatten(0, 1) for a in (x, u)]
    outputs = []
    for i in range(0, len(start), 16):
        z, a = start[i:i+16, None], command[i:i+16]
        for j in range(5):
            history = z[:, -3:]
            encoded = model.action_encoder(a[:, max(0, j-2):j+1].contiguous())
            prediction = model.predictor(history, encoded)
            y = model.pred_proj(prediction.flatten(0, 1)).view_as(history)
            z = torch.cat((z, y[:, -1:]), dim=1)
        outputs.append(z[:, 1:].cpu().numpy())
    return np.concatenate(outputs).reshape(len(x), 4, 5, 192)


def validate_inputs(panel: dict, arrays: dict, pilot: bool) -> None:
    starts, commands = [], []
    raw = run.study.twins.manifests()[1]
    for k, _ in run.clips.batches():
        if not k.startswith("fit-"):
            continue
        z = run.clips.load(run.clips.CACHE/str(panel["w"])/"original"/(k+".npy"),
                           panel["samples"][k]["original"])
        a = run.clips.load(run.clips.CACHE/"command"/(k+".npy"), raw["samples"][k]["command"])
        starts.append(z[:, 0])
        commands.append(a[:, :5])
        if pilot:
            break
    n = 4 if pilot else 4096
    z, u = np.concatenate(starts)[:n], np.concatenate(commands)[:n]
    for j in range(4):
        reordered = u.copy()
        if j % 2:
            reordered[:, [1, 2]] = u[:, [2, 1]]
        check(np.array_equal(arrays["start"][:, j], z[np.arange(n) ^ (j // 2)])
              and np.array_equal(arrays["commands"][:, j], reordered), "Mismatched latent inputs")


@torch.no_grad()
def validate_pixels(w: int, model, stream, data: dict) -> None:
    pre, _ = fit.tokens.preprocess()
    scale = run.study.twins.manifests()[0]["normalization"]
    mean, std = (np.array(scale[k], np.float32) for k in ("mean", "std"))
    offset = 0
    for i, pictures, commands in run.batches(stream):
        n = len(pictures)
        normalized = ((commands - mean) / std).reshape(n, 4, 5, 10)
        check(offset == i and np.array_equal(data["commands"][i:i+n], normalized),
              "Network did not use the physical actions")
        actual = data["truth"][i:i+n].reshape(-1, 192)
        rgb = pictures.reshape(-1, 224, 224, 3)
        for j in range(0, len(rgb), 16):
            x = torch.from_numpy(rgb[j:j+16]).movedim(3, 1)
            image = pre({"pixels": x})["pixels"].float().contiguous().to(fit.DEVICE)
            cls = model.encoder(image, interpolate_pos_encoding=True).last_hidden_state[:, 0]
            y = model.projector(cls).cpu().numpy()
            check(np.array_equal(y, actual[j:j+16]), "Wrong physical label")
        offset += n
        if not i % 256:
            print("Rebuilt order targets", w, i, flush=True)
    check(offset == len(data["truth"]), "Missing frames")


def audit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    inventory, stream, config = run.configuration(gpu, args.pilot)
    book = None if args.pilot else record(config)
    proofs = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            before = fit.hashes(model)
            submitted = (run.extract(model, w, panel, None, True) if args.pilot else inputs(w, book))
            validate_inputs(dict(panel, w=w), submitted, args.pilot)
            forecast = rebuild(model, submitted["start"], submitted["commands"])
            check(np.array_equal(forecast, submitted["frozen"]), "Different model rollout")
            validate_pixels(w, model, stream, submitted)
            proofs[str(w)] = {k: digest(v) for k, v in submitted.items()}
            check(before == fit.hashes(model), "Unexpected learning")
            del model, submitted, forecast
            torch.cuda.empty_cache()
    check(config == run.configuration(gpu, args.pilot)[2], "Inputs changed")
    if not args.pilot:
        check(book == record(config) and proofs == book["weights"], "Unverified inputs")
        path = OUT/"tokens_replay.json"
        run.clips.save(path, dict(record=sha(OUT/"tokens.json"), weights=proofs), args.verify)
        if args.verify:
            run.clips.save(OUT/"tokens_replay.verified.json", dict(record=sha(path)), False)
            training(gpu)
    print("Verified independent training inputs", len(config["origins"]), flush=True)


if __name__ == "__main__":
    audit(run.options(__doc__))
