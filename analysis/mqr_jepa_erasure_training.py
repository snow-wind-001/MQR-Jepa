"""Audit training sequences, causal state updates, and saved observers."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_training as training
from mqr.jepa import erasure_memory as mem


def sampling(lengths: np.ndarray, seed: int, pilot: int, seq: tuple) -> None:
    """Construct all eligible rows via terminal exclusions rather than concatenating ranges."""
    ends = lengths.cumsum()
    indices = np.arange(ends[-1])
    legal = indices[indices + 50 < ends[np.searchsorted(ends, indices, side="right")]]
    rng = np.random.default_rng(904718 + seed)
    count = 150 if pilot else 13045
    starts = legal[rng.integers(0, len(legal), (count, 128))]
    flags = rng.random(starts.shape) < .5
    check(np.array_equal(starts, np.vstack([v[0] for v in seq])) and
          np.array_equal(flags, np.vstack([v[1] for v in seq])) and
          np.array_equal(np.searchsorted(ends, starts, side="right"),
                         np.searchsorted(ends, starts + 50, side="right")),
          "Clip sampling or continuity mismatch")
    for i, (_, _, lr) in enumerate(seq):
        check(len(lr) == ((60, 90) if pilot else (5218, 7827))[i] and
              np.isclose(lr.max(), .0003) and np.isclose(lr[0], .000003)
              and lr[0] == lr[-1] and (np.diff(lr[:lr.argmax()+1]) > 0).all()
              and (np.diff(lr[lr.argmax():]) < 0).all(), "Bad learning-rate schedule")


def direct_step(net, h: torch.Tensor, u: torch.Tensor, coupled: bool = True) -> torch.Tensor:
    """Independent block transform in float64, cyclic pairs indexed explicitly."""
    def rotate(x, t, offset=0):
        left = torch.arange(offset, 128, 2, device=x.device)
        right = (left + 1) % 128
        f = torch.complex(x[:, left], x[:, right]) * torch.polar(torch.ones_like(t), t)
        out = torch.empty_like(x)
        out[:, left], out[:, right] = f.real, f.imag
        return out

    cmd = u.flatten(1)
    delta = u.mean(1) / 4.
    if net.arm not in ("integral", "gru"):
        out = torch.tanh(net.transport(torch.cat((h, cmd), 1)))
        delta = delta + out[:, :2]/4.
    elif net.arm == "gru":
        delta = delta + torch.tanh(net.shift(torch.cat((h, cmd), 1))) / 4.
    t = torch.cat([delta*k for k in range(1, 33)], 1)
    if net.arm == "integral":
        return rotate(h, t)
    if net.arm == "gru":
        y = rotate(h, t)
        w = net.mix.tanh()
        return (1.-w)*y + w*net.cell(cmd, y)
    if net.arm == "add":
        return rotate(h, t) + out[:, 2:]/10.
    if net.arm == "parallel":
        return rotate(h, t + (out[:, 2:66]+out[:, 66:])/10.)
    start = rotate(h, t + out[:, 2:66]/10.)
    return rotate(start, out[:, 66:]/10., 1) if coupled else start


@torch.no_grad()
def verify(args) -> None:
    gpu = training.data.setup()
    folder, cache = training.folders(args.seed, args.pilot)
    spec, a = training.source("pilot" if args.pilot else "fit", gpu)
    seq = training.schedule(a["lengths"], args.seed, args.pilot)
    sampling(a["lengths"], args.seed, args.pilot, seq)
    design = training.design(args.seed, args.pilot, gpu, spec, seq)
    check(read(folder / "design.json") == design, "Training protocol changed")
    test = np.array(spec["origins"])[:, 0]
    check(len(np.unique(test)) == len(test), "Reused episode")
    if not args.pilot:
        for other in ("dev", "pilot"):
            row = training.parent(other, gpu)[0]
            check(row["source"] == spec["source"] and not set(test).intersection(x[0] for x in row["origins"]),
                  "Training/evaluation overlap")
    chart = training.restore("chart", args.seed, args.pilot)
    stats = torch.tensor(spec["scale"], dtype=torch.float32, device="cuda:0")
    i = seq[1][0][0, :16]
    x = torch.from_numpy(a["z"][i[:, None]+np.arange(0, 51, 5)]).to("cuda:0")
    u = torch.from_numpy(a["actions"][i[:, None]+np.arange(50)]).to("cuda:0").view(16, 10, 5, 2)
    z = x.clone()
    empty = torch.from_numpy(a["hidden"]).to(x.device)
    z[:, 2:] = empty
    check(torch.equal((u*stats[1] + stats[0]).clamp(-1., 1.), mem.raw_controls(u, stats)),
          "Different physical action conversion")
    result = {}
    dec = None
    for phase in training.PHASES:
        item = signed(folder / f"{phase}.json")
        init = training.create(phase, args.seed)
        check(item["init"] == training.labels(training.arrays(init)), "Changed initial model")
        trace = training.archive.retrieve(cache / f"{phase}-loss.npz", item["trace"])["trace"]
        check(trace.shape == (len(seq[int(phase!="chart")][0]), 4) and len(trace)==item["steps"] and
              np.isfinite(trace).all() and np.min(trace) >= 0 and trace[-1, -1] > 0 and
              item["weights"] != item["init"], "Invalid training trace")
        rec = dict(file=sha(folder / f"{phase}.json"), parameters=item["parameters"],
                   last=trace[-min(128,len(trace)):].astype(float).mean(0).tolist())
        result[phase] = rec
        if phase == "chart":
            continue
        initial = {k:v for k,v in item["init"].items() if k.startswith("decoder.")}
        check(initial and (dec is None or initial == dec), "Decoder mismatch")
        dec = initial
        obs = training.restore(phase, args.seed, args.pilot)
        h, y = obs.infer(chart, mem.Prefix(z, u), empty, stats)
        check(torch.isfinite(h).all() and torch.isfinite(y).all(), "Invalid first readout")
        rec.update(hidden=digest(h.cpu().numpy()), prediction=digest(y.cpu().numpy()))
        h0 = h.double()
        x0 = mem.raw_controls(u, stats)[:, -1].double()
        obs = obs.double()
        out = obs.advance(h0, x0)
        manual = direct_step(obs, h0, x0)
        rec["max_difference"] = float((out-manual).abs().max())
        check(rec["max_difference"] < 1.e-12, "Different saved update")
        if phase in ("ring", "parallel", "integral"):
            check((out.norm(dim=1)-h0.norm(dim=1)).abs().max() < 1.e-12,
                  "Nonorthogonal update")
    training.seal(folder / "audit.json", dict(design=sha(folder / "design.json"),
                  fit=len(test), models=result), args.verify)
    print("Audited observer training", args.seed, len(result), flush=True)


if __name__ == "__main__":
    verify(training.options())
