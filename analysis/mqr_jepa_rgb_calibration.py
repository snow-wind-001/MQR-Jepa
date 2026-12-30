"""Rebuild the two conditional predictor populations without the calibration hooks."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check
from experiments import mqr_jepa_rgb_calibration as run

fit, old, sha = run.fit, run.old, run.sha


def windows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B,8,D] -> first three positions and four contiguous three-position contexts."""
    check(x.ndim == 3 and x.shape[1] == 8, "Wrong temporal axis")
    full = x[:, 1:7].unfold(1, 3, 1).permute(1, 0, 3, 2)
    return x[:, :3], full.reshape(-1, 3, x.shape[2])


class Moments:
    """Reduce per-batch sums and sums of squares independently on CPU."""

    def __init__(self, width: int) -> None:
        self.totals = np.zeros((2, width))
        self.rows = 0

    def add(self, tensor: torch.Tensor) -> None:
        x = tensor.cpu().numpy().astype(float)
        check(x.ndim == 2 and x.shape[1] == self.totals.shape[1], "Wrong BN input")
        self.totals[0] += x.sum(0)
        self.totals[1] += np.einsum("ij,ij->j", x, x)
        self.rows += len(x)

    def summarize(self, layer, data: dict, key: str, count: int) -> dict:
        check(count == self.rows and count > 0, "Wrong population count")
        mean, raw2 = self.totals / count
        var = np.maximum(0., raw2 - mean**2)
        mu, sigma = (data[key + "." + k] for k in ("running_mean", "running_var"))
        check(np.allclose(mean, mu, rtol=1.e-7, atol=2.e-12)
              and np.allclose(var, sigma, rtol=1.e-6, atol=2.e-11), "Different population moments")

        def scale(m, v):
            center = (mean - m) / np.sqrt(v + layer.eps)
            spread = np.sqrt(var / (v + layer.eps))
            return dict(center=float(np.sqrt(np.mean(center**2))), spread=float(np.sqrt(np.mean(spread**2))),
                        median=float(np.median(spread)), minimum=float(np.min(spread)))

        new = scale(mu.astype(float), sigma.astype(float))
        check(new["center"] < .001 and new["spread"] <= 1.000001, "Inconsistent normalization")
        return dict(old=scale(layer.running_mean.cpu().double().numpy(), layer.running_var.cpu().double().numpy()),
                    revised=new, var_below_eps=int((var < layer.eps).sum()), rows=count,
                    max_mean=float(abs(mean - mu).max()), max_var=float(abs(var - sigma).max()))


def restore_h(model, data: dict, h: np.ndarray) -> None:
    """Compare first, middle and last training clips in exact sixteen-image calls."""
    x = data["pixels"]
    for i in sorted({0, len(x) // 2, len(x) - 2}):
        frames = old.inputs.normalize(x[i:i+2]).reshape(16, 3, 224, 224).to(fit.DEVICE)
        feature = model.encoder(frames, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        check(np.array_equal(feature.cpu().numpy().reshape(2, 8, 192), h[i:i+2]), "Wrong training CLS")


def rebuild(model, values: dict, commands: np.ndarray, device: str) -> dict:
    """Reconstruct inputs to BN directly from exposed layers and known sequence lengths."""
    h = values["h"]
    projection = model.projector.net
    predictor = model.pred_proj.net
    n = len(h)
    width = projection[1].num_features
    check(n == len(commands) and n % fit.BATCH == 0 and all(not m.training for m in model.modules()),
          "Changed training source count or inference mode")
    acc = {k: Moments(width) for k in run.KEYS}
    center, variance = (torch.from_numpy(values["new_z." + k]).to(device) for k in run.bn.FIELDS)
    for i in range(0, n, fit.BATCH):
        raw = torch.from_numpy(h[i:i + fit.BATCH]).to(device).flatten(0, 1)
        actions = windows(model.action_encoder(torch.from_numpy(commands[i:i + fit.BATCH]).to(device)))
        x = projection[0](raw)
        acc["new_z"].add(x)
        corrected = torch.nn.functional.batch_norm(x, center, variance, projection[1].weight, projection[1].bias,
                                                  training=False, eps=projection[1].eps)
        for key, inputs in (("p_given_old", projection[1](x)), ("p_given_new", corrected)):
            z = projection[3](projection[2](inputs)).reshape(fit.BATCH, 8, -1)
            for block, u in zip(windows(z), actions, strict=True):
                joint = model.predictor(block, u).flatten(0, 1)
                acc[key].add(predictor[0](joint))
    return {k: v.summarize(projection[1] if k == "new_z" else predictor[1], values, k,
                           n * (8 if k == "new_z" else 15)) for k, v in acc.items()}


@torch.inference_mode()
def audit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    plan, raw = old.registered(gpu)
    book = old.trained(gpu)
    out, cache = run.roots(args.pilot)
    receipt = run.validate(gpu, args.pilot, plan)
    data = run.training(raw, args.pilot)
    report = dict(receipt=sha(out / "receipts.json"), models={})
    with sdpa_kernel_context("math"):
        for w, name in run.selected(args.pilot):
            record = receipt["models"][str(w)][name]
            arrays = run.archive(cache, w, name, record, len(data["command"]))
            model, net, _ = fit.restore(w, name, run.N, book, fit.DEVICE)
            before = run.storage.hashes(model)
            restore_h(model, data, arrays["h"])
            measures = rebuild(model, arrays, data["command"], fit.DEVICE)
            check(before == run.storage.hashes(model), "Audit changed the frozen model")
            report["models"].setdefault(str(w), {})[name] = measures
            print("Checked calibration", w, name, flush=True)
            del arrays, model, net
            gc.collect()
            torch.cuda.empty_cache()
    check(receipt == run.validate(gpu, args.pilot, plan) and book == old.trained(gpu), "Changed fit receipts")
    old.seal(out / "checks.json", report, args.verify)
    print("Verified calibration checks", len(run.selected(args.pilot)), flush=True)


if __name__ == "__main__":
    audit(run.parser())
