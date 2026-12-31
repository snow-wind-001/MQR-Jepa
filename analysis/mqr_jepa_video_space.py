"""Verify local content through the original LeWM encode entry and independent gridding."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_video_content as baseline
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_video_space as run


def capture(model, random, image) -> dict:
    """Obtain the same activations through ordinary inference, without requesting hidden layers."""
    value, hooks = {}, []
    def attach(block, key):
        def save(_, args, out):
            value[key] = out
        hooks.append(block.register_forward_hook(save))
    attach(model.encoder.embeddings, "initial")
    attach(model.encoder.encoder.layer[5], "middle")
    attach(model.encoder.layernorm, "final")
    attach(random.layernorm, "random")
    try:
        value["projected"] = model.encode({"pixels": image[:, None]})["emb"][:, 0]
        random(pixel_values=image, interpolate_pos_encoding=True)
        return value
    finally:
        for hook in hooks:
            hook.remove()


def panels(x: np.ndarray) -> tuple:
    """Use pixel indices, independent of the data producer's tensor format."""
    out, colors = [], []
    for i in range(0, len(x), 32):
        v = x[i:i+32].astype(np.int16)
        a = (v[..., 0] - v[..., 1] > 48) & (v[..., 0] - v[..., 2] > 48)
        count = np.zeros((len(v), 32, 32))
        c = np.zeros((*count.shape, 3))
        for r in range(7):
            for j in range(7):
                count += a[:, r::7, j::7]
                c += v[:, r::7, j::7]
        out.append(count / 49.)
        colors.append(c / 49. / 255.)
    return np.concatenate(out), np.concatenate(colors)


def grid(a: np.ndarray) -> np.ndarray:
    """Expand piecewise-constant predictions to pixels before averaging into evaluation bins."""
    outputs = []
    for i in range(0, len(a), 32):
        images = a[i:i+32].repeat(224//a.shape[1], axis=1).repeat(224//a.shape[2], axis=2)
        bins = images.reshape(len(images), 14, 16, 14, 16).sum((2, 4)) / 256.
        outputs.append(bins.reshape(len(images), -1))
    return np.concatenate(outputs)


def patch_view(data: np.ndarray) -> np.ndarray:
    return np.stack([data[:, r::2, c::2] for r in range(2) for c in range(2)], -1).reshape(-1, 256, 4)


def dense(t: np.ndarray) -> np.ndarray:
    v = np.empty((len(t), 32, 32))
    for j in range(4):
        v[:, j//2::2, j%2::2] = t[:, :, j].reshape(-1, 16, 16)
    return v


def fit(x: np.ndarray, y: np.ndarray) -> tuple:
    a = x.reshape(-1, x.shape[-1])
    b = y.reshape(-1, y.shape[-1])
    mean, center = a.mean(0, dtype=float), b.mean(0, dtype=float)
    covariance = np.zeros((a.shape[1], a.shape[1]))
    cross = np.zeros((a.shape[1], b.shape[1]))
    for start in range(0, len(a), 12288):
        v = a[start:start+12288] - mean
        covariance += v.T @ v
        cross += v.T @ (b[start:start+12288] - center)
    reg = .01 * np.maximum(covariance.diagonal(), len(a)*1.e-20)
    weight = np.linalg.solve(covariance + np.diag(reg), cross)
    return weight, center - mean @ weight


def recompute(x: dict, fine: np.ndarray, colors: np.ndarray, mask: np.ndarray, n: int,
              heads: dict, proposed: dict) -> float:
    errors = []
    def close(a, b):
        check(a.shape == b.shape, "Output size mismatch")
        diff = float((abs(a-b)/(1.+abs(b))).max())
        errors.append(diff)
        check(diff < 1.e-6, f"Different readout {diff}")

    def readout(k, values, targets):
        w, b = fit(values[:n], targets[:n])
        close(heads[k+"_w"], w)
        close(heads[k+"_b"], b)
        return np.concatenate([values[j:j+80].astype(float) @ w + b for j in range(0, len(values), 80)])

    check(set(proposed) == set(run.ALL), "Incomplete readout")
    for k in run.GLOBAL:
        close(proposed[k], readout(k, x[k], mask))
    v = patch_view(fine)
    for k in run.LOCAL:
        pred = dense(readout(k, x[k], v))
        close(proposed[k], grid(pred))
        if k == "final":
            close(proposed["reversed"], grid(pred[:, ::-1, ::-1]))
    coarse = v.mean(-1, keepdims=True)
    close(proposed["ideal7"], grid(fine))
    close(proposed["ideal14"], grid(coarse.reshape(-1, 16, 16)))
    close(proposed["color"], grid(readout("color", colors, fine[..., None])[..., 0]))
    close(proposed["block"], grid(readout("block", x["final"], coarse).reshape(-1, 16, 16)))
    close(proposed["mean"], np.broadcast_to(mask[:n].mean(0), mask.shape))
    return max(errors)


def score(table: dict, labels: dict, inv: np.ndarray, decoded: dict, cut: int) -> dict:
    starts = table["starts"][cut:]
    ids = starts[:, 0]
    idx = inv[cut:]
    truth = labels["target"][idx, :196]
    area = labels["count"][idx]
    other = run.previous.vc.mismatched(starts)
    count = len(np.unique(ids))
    sample = np.random.default_rng(214089).integers(count//4, size=(10000, count//4))
    report = {}
    for j in (6, 8, 10):
        delta = truth[:, j] - truth[:, 5]
        def mse(x):
            return baseline.by_episode(np.square(x).mean(1)[None], ids)
        def average(x):
            return x.reshape(-1, 4).mean(1)[sample].mean(1)
        denom = mse(delta)
        center = labels["target"][idx, 196:]
        move = np.linalg.norm(center[:, j] - center[:, 5], axis=-1)
        ok = (area[:, j] > 0) & (area[:, 5] > 0)
        groups = dict(small=ok & (move <= 2.), medium=ok & (move > 2.) & (move <= 8.),
                      large=ok & (move > 8.))
        values, arrays = {}, {}
        for k in (*run.ALL, "other"):
            code = decoded["final" if k == "other" else k]
            estimate = code[idx[other if k == "other" else np.arange(len(ids)), j]]
            diff = estimate - code[idx[:, 5]] - delta
            e = arrays[k] = mse(diff)
            values[k] = dict(ratio=float(e.mean()/denom.mean()),
                             interval=np.quantile(average(e)/average(denom), [.025, .975]).tolist(),
                             absolute=float(mse(estimate - truth[:, j]).mean()),
                             clipped=float(mse(np.clip(estimate, 0., 1.) - truth[:, j]).mean()),
                             motion={g: float(np.square(diff[z]).sum()/np.square(delta[z]).sum())
                                     if np.square(delta[z]).sum() > 0. else None for g, z in groups.items()})
        for k, v in arrays.items():
            values[k]["final_minus"] = np.quantile(average(arrays["final"] - v)/average(denom),
                                                   [.025, .975]).tolist()
        report[str(5*(j-5))] = values
    return report


def main() -> None:
    a, gpu = run.previous.video.options(), run.source.visual.setup()
    spec, table, labels, mapping, cut = run.inputs(a.pilot, gpu)
    root, cache = run.paths(a.pilot)
    record = signed(root / "submitted.json")
    check(spec == read(root / "design.json") and record["design"] == sha(root / "design.json"),
          "Changed spatial probe")
    frames, inv, support, z = mapping
    rgb = run.previous.camera(frames, a.pilot)
    fine, colors = panels(rgb)
    check(digest(patch_view(fine)) == record["sub"], "Misregistered red cells")
    model, random = run.models()
    features = run.extract(model, random, rgb, capture)
    check(record["features"] == {k: digest(v) for k, v in features.items()}
          and record["models"] == [run.archive.hashes(t) for t in (model, random)]
          and np.array_equal(features["projected"], z), "Different frozen activations")
    weights = run.archive.retrieve(cache / "weights.npz", record["weights"])
    results = run.archive.retrieve(cache / "estimates.npz", record["estimates"])
    gap = recompute(features, fine, colors, labels["target"][:, :196], len(support), weights, results)
    report = score(table, labels, inv, results, cut)
    short, long = report["5"], report["25"]
    approved = short["final"]["ratio"] < min(1., short["projected"]["ratio"]) and all(
        long["final"]["ratio"] < long[k]["ratio"] for k in ("projected", "other", "reversed"))
    reference = signed(run.previous.paths(int(bool(a.pilot)))[0] / "audit.json")["scores"]["48"]["scores"]
    for k, v in report.items():
        y = reference[k]["metrics"]["observed"]
        check(abs(y["ratio"] - v["projected"]["ratio"]) < 1.e-8, "Changed original probe")
    run.seal(root / "audit.json", dict(submitted=sha(root / "submitted.json"), gap=gap, scores=report,
                                        eligible=approved, n=len(frames), fit=len(support)), a.verify)
    print("Verified frozen spatial readouts", len(frames), flush=True)


if __name__ == "__main__":
    main()
