"""Frozen LeWM per-frame content at the projected, global and local representations."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_video_content as previous
from mqr.jepa import patch_content as pc

archive, seal, source = previous.archive, previous.seal, previous.source
LOCAL = ("initial", "middle", "final", "random")
GLOBAL = ("projected", "cls", "pooled")
ALL = (*LOCAL, *GLOBAL, "block", "color", "reversed", "ideal7", "ideal14", "mean")
SEED = 192041


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        p = source.CACHE / "space" / f"trial{pilot}"
        return p, p / "arrays"
    return source.OUT / "space", source.CACHE / "space"


def inputs(pilot: int, gpu: str) -> tuple:
    trial = int(bool(pilot))
    parent, table, data = previous.inputs(trial, gpu)
    root, cache = previous.paths(trial)
    book = signed(root / "submitted.json")
    check(read(root / "design.json") == parent and sha(root / "design.json") == book["design"]
          and signed(root / "audit.json")["submitted"] == sha(root / "submitted.json"),
          "Unverified global probe")
    frame_data = previous.code_indices(table, data, parent)
    cut = previous.video.batches(table["starts"][:, 0], pilot)[0][0]
    y = archive.retrieve(cache / "labels48.npz", book["thresholds"]["48"]["labels"])
    files = (Path(__file__), Path(pc.__file__), ROOT / "analysis/mqr_jepa_video_space_protocol.md",
             ROOT / "test_mqr_jepa_video_space.py", ROOT / "analysis/mqr_jepa_video_space.py")
    settings = dict(pilot=pilot, parent=sha(root / "audit.json"), seed=SEED, names=list(ALL),
                    gpu=gpu, files={str(p.relative_to(ROOT)): sha(p) for p in files})
    return settings, table, y, frame_data, cut


def models() -> tuple:
    model = source.model()
    torch.manual_seed(SEED)
    config = deepcopy(model.encoder.config)
    random = type(model.encoder)(config).eval().requires_grad_(False).cuda()
    return model, random


def targets(images: np.ndarray) -> tuple:
    """Fixed threshold 48. Local supervision uses four red fractions at 7-pixel resolution."""
    visible, colors = [], []
    for j in range(0, len(images), 128):
        x = images[j:j+128]
        red = x[..., 0].astype(np.int16) - x[..., 1:].max(-1) > 48
        visible.append(pc.average(red[..., None], 7)[..., 0])
        colors.append(pc.average(x, 7) / 255.)
    return pc.split(np.concatenate(visible)), np.concatenate(colors)


@torch.inference_mode()
def extract(model, random, x: np.ndarray, capture=None) -> dict:
    """Collect aligned frozen features with exactly the original 128-row padding."""
    n = len(x)
    out = {k: np.empty((n, 256, 192), np.float32) for k in LOCAL}
    out.update({k: np.empty((n, 192), np.float32) for k in GLOBAL})
    for j in range(0, n, 128):
        s = slice(j, min(n, j+128))
        amount = s.stop - j
        pixels = np.zeros((128, 224, 224, 3), dtype=np.uint8)
        pixels[:amount] = x[s]
        image = source.visual.pixels(pixels)
        if capture is None:
            record = model.encoder(image, interpolate_pos_encoding=True, output_hidden_states=True)
            check(len(record.hidden_states) == 13, "Unexpected transformer")
            final = record.last_hidden_state
            pack = dict(initial=record.hidden_states[0], middle=record.hidden_states[6], final=final,
                        projected=model.projector(final[:, 0]),
                        random=random(image, interpolate_pos_encoding=True).last_hidden_state)
        else:
            pack = capture(model, random, image)
        out["projected"][s] = pack["projected"][:amount].cpu().numpy()
        out["cls"][s] = pack["final"][:amount, 0].cpu().numpy()
        for k in LOCAL:
            check(pack[k].shape == (128, 257, 192), "Different ViT layout")
            out[k][s] = pack[k][:amount, 1:].cpu().numpy()
        out["pooled"][s] = out["final"][s].mean(1)
        del pack
        if capture is None:
            del record, final
        if (j//128 + 1) % 12 == 0:
            print("Read shared ViT observations", s.stop, flush=True)
    return out


def project(x: dict, sub: np.ndarray, colors: np.ndarray, target: np.ndarray, n: int) -> tuple:
    weights, results = {}, {}
    def fit(name, a, b):
        dims = a.shape[-1]
        head = pc.fit(a[:n].reshape(-1, dims), b[:n].reshape(-1, b.shape[-1]), device="cuda:0")
        weights[name + "_w"], weights[name + "_b"] = head
        return pc.apply(head, a)
    for name in GLOBAL:
        results[name] = fit(name, x[name], target)
    for name in LOCAL:
        values = pc.join(fit(name, x[name], sub))
        results[name] = pc.transfer(values)
    coarse = sub.mean(-1, keepdims=True)
    raw = fit("block", x["final"], coarse)
    results["block"] = pc.transfer(raw.reshape(-1, 16, 16))
    detailed = pc.join(sub)
    colors = colors.reshape(len(sub), -1, 3)
    rgb = fit("color", colors, detailed.reshape(len(sub), -1, 1))
    results["color"] = pc.transfer(rgb.reshape(-1, 32, 32))
    results["ideal7"] = pc.transfer(detailed)
    results["ideal14"] = pc.transfer(coarse.reshape(-1, 16, 16))
    results["reversed"] = results["final"][:, ::-1].copy()
    results["mean"] = np.broadcast_to(target[:n].mean(0), target.shape).copy()
    check(set(results) == set(ALL), "Missing content control")
    return weights, results


def main() -> None:
    args, gpu = previous.video.options(), source.visual.setup()
    spec, _, labels, mapping, _ = inputs(args.pilot, gpu)
    root, cache = paths(args.pilot)
    seal(root / "design.json", spec, False)
    frames, _, support, z = mapping
    check(np.array_equal(support, np.arange(len(support))), "Unordered split")
    images = previous.camera(frames, args.pilot)
    sub, colors = targets(images)
    model, random = models()
    signatures = [archive.hashes(t) for t in (model, random)]
    features = extract(model, random, images)
    check(np.array_equal(features["projected"], z)
          and [archive.hashes(t) for t in (model, random)] == signatures, "Different global trajectory")
    weights, estimates = project(features, sub, colors, labels["target"][:, :196], len(support))
    record = dict(design=sha(root / "design.json"), models=signatures, sub=digest(sub),
                  features={k: digest(v) for k, v in features.items()},
                  weights=archive.retain(cache / "weights.npz", weights, args.verify),
                  estimates=archive.retain(cache / "estimates.npz", estimates, args.verify))
    check(spec == inputs(args.pilot, gpu)[0], "Changed source")
    seal(root / "submitted.json", record, args.verify)
    print("Submitted per-frame probes", len(frames), flush=True)


if __name__ == "__main__":
    main()
