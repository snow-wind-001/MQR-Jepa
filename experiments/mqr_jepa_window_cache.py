"""Build causal two-anchor rollouts from the verified LeWM window predictor."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import signed, sha
from experiments import mqr_jepa_erasure_forecast as prev

fit, data, twin = prev.fit, prev.data, prev.twin
seal, archive = fit.seal, fit.archive
N, SEED = 512, 371631
OUT, CACHE = data.OUT/"innovation", data.CACHE/"innovation"


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.pilot < 0:
        p.error("Use positive numbers for separate wiring tests")
    return args


def paths(pilot: int, name: str = "cache") -> tuple[Path, Path]:
    if pilot:
        path = CACHE/f"pilot{pilot}"/name
        return path, path/"arrays"
    return OUT/name, CACHE/name


def select(lengths: np.ndarray, trial: bool = False) -> tuple[np.ndarray, int]:
    """Return [origin, absolute time] and a holdout cut at a video boundary."""
    rng = np.random.default_rng(SEED)
    pool = np.flatnonzero(lengths >= 56)
    test = 8 if trial else 512
    if (lengths.ndim != 1 or lengths.dtype.kind not in "iu" or len(pool) <= test
            or (lengths <= 0).any() or (trial and len(pool) != 32)):
        raise ValueError("Need sufficiently many complete histories")
    order = pool if trial else rng.permutation(pool)
    offsets = lengths.cumsum()-lengths
    samples = []
    for j, e in enumerate(order):
        available = lengths[e] - 55
        count = 1 if trial or j >= len(order)-test else min(16, available)
        times = rng.choice(available, count, replace=False)
        samples.extend((e, offsets[e]+t) for t in times)
    return np.array(samples, np.int64), len(samples)-test


def table(pilot: int, gpu: str) -> tuple:
    split = "pilot" if pilot else "fit"
    source, inputs = fit.source(split, gpu)
    table, cut = select(inputs["lengths"], bool(pilot))
    refs = (Path(__file__), ROOT/"analysis/mqr_jepa_window_cache.py",
            ROOT/"analysis/mqr_jepa_window_memory_protocol.md", ROOT/"test_mqr_jepa_window_cache.py",
            Path(prev.__file__), Path(twin.__file__), Path(fit.__file__))
    manifest = {str(s): prev.parents(s, pilot, gpu, source["source"]) for s in prev.trials(pilot)[0]}
    spec = dict(pilot=pilot, split=split, gpu=gpu, batch=N, models=manifest,
                parent=sha(data.folders(split, 3 if pilot else 0)[0]/"audit.json"),
                source=source["source"], schedule=digest(table), train=cut, check=len(table)-cut,
                files={str(f.relative_to(ROOT)): sha(f) for f in refs})
    return spec, inputs, table


def context(inputs: dict, starts: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Only the two visible codes and executed commands go to the predictor."""
    first = inputs["z"][starts[:, None]+np.array([0, 5])]
    u = inputs["actions"][starts[:, None]+np.arange(55)].reshape(len(starts), 11, 10)
    check(np.isfinite(first).all() and np.isfinite(u).all(), "Nonfinite causal inputs")
    return torch.from_numpy(first), torch.from_numpy(u)


def forecast(model, anchors: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """One blind five-step guess, then a rolling series with only two real anchors."""
    if (anchors.shape != (len(actions), 2, 192) or actions.ndim != 3
            or actions.shape[1] < 2 or actions.shape[-1] != 10 or model.training):
        raise ValueError("Two anchors and a full executed prefix required")
    out = [model.predict(anchors[:, :1], model.action_encoder(actions[:, :1]))[:, -1]]
    frames = anchors
    for t in range(1, actions.shape[1]):
        command = actions[:, max(0, t-2):t+1]
        y = model.predict(frames, model.action_encoder(command))[:, -1:]
        out.append(y[:, 0])
        frames = torch.cat((frames[:, -2:], y), 1)
    return torch.stack(out, 1)


@torch.inference_mode()
def main() -> None:
    args = options()
    cfg, x, rows = table(args.pilot, data.setup())
    folder, cache = paths(args.pilot)
    seal(folder/"design.json", cfg, False)
    stamp = sha(folder/"design.json")
    archive.retain(cache/"indices.npz", {"episodes":rows}, args.verify)
    items = {}
    for tag in cfg["models"]:
        file = folder/(tag+".json")
        finished = file.with_suffix(".verified.json") if args.verify else file
        if args.resume and finished.exists():
            item = signed(file) if args.verify else read(file)
            check(item["design"] == stamp and item["seed"] == int(tag), "Stale cache")
        else:
            net = twin.restore(int(tag), prev.trials(args.pilot)[2])
            chunks = []
            for start in range(0, len(rows), N):
                a, u = context(x, rows[start:start+N, 1])
                z = forecast(net, a.cuda(), u.cuda()).cpu().numpy()
                check(np.isfinite(z).all() and z.shape == (len(a), 11, 192), "Invalid rollouts")
                chunks.append(z)
            sig = archive.retain(cache/(tag+".npz"), dict(prior=np.concatenate(chunks)), args.verify)
            seal(file, dict(design=stamp, seed=int(tag), arrays=sig), args.verify)
            del net, chunks
        items[tag] = sha(file)
        print("Submitted causal window histories", tag, len(rows), flush=True)
    seal(folder/"submitted.json", dict(design=stamp, items=items), args.verify)


if __name__ == "__main__":
    main()
