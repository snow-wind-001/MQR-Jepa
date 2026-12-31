"""Reconstruct corrected JEPA forecasts from real anchors, saved weights and commands."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_erasure_forecast as review
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_window_residual as run

wm = run.wm


def loop(layer: torch.Tensor, angles: torch.Tensor, shifted: bool) -> torch.Tensor:
    """Disjoint pair rotations by explicit indices, including the wraparound pair."""
    i = torch.arange(0, 96, 2, device=layer.device) + int(shifted)
    j = (i+1)%96
    y = layer.clone()
    c, s = angles.cos(), angles.sin()
    y[:, i] = c*layer[:, i] - s*layer[:, j]
    y[:, j] = s*layer[:, i] + c*layer[:, j]
    return y


def rebuild(net: wm.Corrector, data: wm.Trajectory, mode: str = "full") -> torch.Tensor:
    """Alternate prefix implementation with a materialized one-step fast weight."""
    a, u, p = data
    if mode == "base":
        return p[:, 1:].clone()
    innovation = a[:, 1] - p[:, 0]
    if mode == "no_innovation":
        innovation = torch.zeros_like(innovation)
    z = torch.cat((a, p[:, 1:]), 1)
    errors = torch.zeros_like(p)
    errors[:, 0] = innovation
    token = net.event(torch.cat((z[:, :-1], z[:, 1:], u, errors), -1))
    states = []
    if net.name == "gru":
        state = token.new_zeros(len(token), 96)
        for event in token.unbind(1):
            state = net.write(event, state)
            states.append(state)
    else:
        start = token.new_zeros(len(token), 96)
        start[:, 0::2] = np.sqrt(2.)
        weights = net.write(token).tanh()*.5
        h = start.clone()
        for j, w in enumerate(weights.unbind(1)):
            if mode == "off":
                states.append(torch.zeros_like(h))
                continue
            if net.name == "sum":
                states.append(weights[:, :j+1].sum(1))
                continue
            if mode == "reset" or net.name == "last":
                h = start
            seq = [j]
            if mode == "swap" and j == 2:
                h, seq = start, [0, 2, 1]
            for k in seq:
                h = loop(h, weights[:, k, :48], False)
                h = loop(h, weights[:, k, 48:], net.name != "parallel")
            check((h.square().sum(1)-96).abs().max() < 1.e-4, "Violation of energy conservation")
            states.append(h-start)
    mem = torch.stack(states[1:], 1)
    v = token[:, 1:]
    x = net.decode(torch.cat((p[:, 1:], v, mem, net.match(v)*mem), -1))
    corrected = p[:, 1:]
    if mode != "only_update":
        corrected = corrected + net.residual(x).tanh()*.5
    if mode != "no_update":
        k = net.key(torch.cat((p[:, 0], u[:, 0]), 1))
        k = k / k.norm(dim=1, keepdim=True).clamp_min(1.e-12)
        w = innovation[:, :, None]*k[:, None]*.5
        corrected = corrected + (net.query(x).tanh() @ w.transpose(1, 2))
    return corrected


def drift(net: wm.Corrector, data: wm.Trajectory, saved: dict) -> dict:
    result = {}
    for key, y in saved.items():
        expected = rebuild(net, data, "full" if key == net.name else key).cpu().numpy()
        diff = float(np.abs(y-expected).max())
        check(np.allclose(y, expected, rtol=2.e-5, atol=1.e-5), "Residual mismatch: "+key)
        result[key] = diff
    return result


def compare(y: np.ndarray, prior: np.ndarray, target: np.ndarray) -> dict:
    """Forecast scores and changes with respect to unmodified strong inference."""
    curves = {}
    for t in (2, 6, 10):
        actual = y[:, t-1]
        base = prior[:, t-1]
        clean = target[:, t-1]
        score, rows = review.metrics(actual, clean)
        base_err = ((base.astype(float)-clean)**2).mean(1)
        curves[str(t)] = dict(**score, lower=int((rows[:, 0]<base_err).sum()),
                              correction=float(((actual.astype(float)-base)**2).mean()))
    return curves


@torch.inference_mode()
def main() -> None:
    args = run.options()
    folder, cache = run.paths(args.seed, args.pilot)
    x, y, spec, seq = run.inputs(args.seed, args.pilot, run.source.data.setup())
    submitted = signed(folder/"submitted.json")
    cut = spec["training"]
    check(submitted["design"] == sha(folder/"design.json") and spec == read(folder/"design.json")
          and set(submitted["items"]) == set(wm.ARMS) and seq[0].max() < cut,
          "Invalid training or validation split")
    data = x.take(slice(cut, None))
    arrays, audit = {}, {}
    for name, ref in submitted["items"].items():
        net = run.restore(args.seed, args.pilot, name)
        file = folder/(name+".json")
        item = signed(file)
        check(ref == sha(file) and item["parameters"] == run.fit.parameters(net), "Changed model")
        trace = run.archive.retrieve(cache/(name+"-loss.npz"), item["history"])["trace"]
        check(trace.shape == (spec["steps"], 3) and np.isfinite(trace).all(), "Incomplete updates")
        results = run.archive.retrieve(cache/(name+"-check.npz"), item["outputs"])
        peak = drift(net, data, results)
        check(not set(arrays) & set(results), "Overlapping methods")
        arrays.update(results)
        audit[name] = dict(parameters=item["parameters"], peak=peak, end=trace[-16:].mean(0).tolist())
    check(set(arrays) == set(run.MODES) and np.array_equal(arrays["base"],
          data.priors[:, 1:].cpu().numpy()), "Missing or modified base")
    clean = y[cut:].cpu().numpy()
    scores = {k: compare(z, arrays["base"], clean) for k, z in arrays.items()}
    run.seal(folder/"audit.json", dict(source=sha(folder/"submitted.json"), audit=audit, scores=scores),
             args.verify)
    print("Reconstructed latent residuals", args.seed, len(clean), len(scores))


if __name__ == "__main__":
    main()
