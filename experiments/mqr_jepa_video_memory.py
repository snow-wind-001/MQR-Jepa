"""Prequential LeWM adaptation with action-conditioned orthogonal video memory."""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_real_lewm as source
from mqr.jepa import video_memory as vm

OUT, CACHE = source.OUT / "adapt", source.CACHE / "adapt"
seal, archive = source.seal, source.archive
SEEDS = (0, 1, 2)
PERMUTATION = 491037
GRID = 65536.
MODES = vm.ARMS + vm.INTERVENTIONS + ("fixed",)


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    check(args.pilot >= 0, "Positive trial number required")
    return args


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        p = CACHE / f"trial{pilot}"
        return p, p / "arrays"
    return OUT, CACHE


def inputs(pilot: int, gpu: str) -> tuple[dict, dict, dict]:
    folder, cache = source.paths(2 if pilot else 0)
    spec = read(folder / "design.json")
    record, audit = [signed(folder / (name + ".json")) for name in ("submitted", "audit")]
    table = archive.retrieve(cache / "clips.npz", record["arrays"])
    check(spec == source.design(2 if pilot else 0, gpu, table)
          and record["design"] == sha(folder / "design.json")
          and audit["submitted"] == sha(folder / "submitted.json"), "Unverified video inputs")
    files = (Path(__file__), Path(vm.__file__), ROOT / "mqr/jepa/erasure_memory.py",
             ROOT / "analysis/mqr_jepa_video_memory_protocol.md", ROOT / "test_mqr_jepa_video_memory.py",
             ROOT / "analysis/mqr_jepa_video_memory.py")
    videos = {k: archive.retrieve(cache / (k + ".npz"), v["arrays"]) for k, v in record["videos"].items()}
    design = dict(pilot=pilot, gpu=gpu, parent=sha(folder / "audit.json"),
                  files={str(p.relative_to(ROOT)): sha(p) for p in files},
                  seeds=[0] if pilot else list(SEEDS), modes=list(MODES), quantization=GRID,
                  permutation=PERMUTATION, recordings=spec["inputs"], views=list(source.VIEWS))
    return design, table, videos


def reflected(future: np.ndarray, stats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Quantize every candidate including the recorded one, after reflecting in physical units.
    rows = vm.reflect(future.astype(np.float64), stats)
    candidates = np.rint(rows.astype(np.float64) * GRID).astype(np.float32) / np.float32(GRID)
    rng = np.random.default_rng(PERMUTATION)
    order = rng.permuted(np.broadcast_to(np.arange(4), (len(rows), 4)), axis=1)
    return candidates[np.arange(len(rows))[:, None], order], (order == 0).argmax(1)


def batches(ids: np.ndarray, pilot: int) -> list[tuple[int, int]]:
    start, end = (4, 8) if pilot else (80, 136)
    check(np.array_equal(np.unique(ids), np.arange(end)) and (np.diff(ids) >= 0).all(),
          "Unexpected episode stream")
    return [(int(np.searchsorted(ids, i)), int(np.searchsorted(ids, i + 4)))
            for i in range(start, end, 4)]


def schedule(ids: np.ndarray, seed: int, pilot: int) -> list[np.ndarray]:
    """Indices for initial training and completed-batch updates, identical across arms."""
    groups = batches(ids, pilot)
    rng = np.random.default_rng(71191 + seed)
    out = [rng.integers(groups[0][0], size=(4 if pilot else 512, 64))]
    for begin, end in groups:
        size = (2 if pilot else 16, 32)
        out.append(np.concatenate((rng.integers(begin, end, size=size),
                                  rng.integers(begin, size=size)), axis=1))
    return out


class Prepared(NamedTuple):
    scale: vm.Scale
    observed: vm.Context
    options: vm.Context
    rollout: torch.Tensor
    base: torch.Tensor
    target: torch.Tensor


@torch.no_grad()
def prepare(model, video: dict, table: dict, pilot: int) -> Prepared:
    """Encode candidates separately. Future images appear only in the reference labels."""
    device = "cuda:0"
    z, priors, rollout = [torch.as_tensor(video[k], device=device) for k in ("z", "prior", "rollout")]
    actions = torch.as_tensor(table["actions"], device=device)
    past, applied, future = z[:, :6].clone().contiguous(), actions[:, :5], actions[:, 5:]
    actual = vm.context(past, applied, priors, future, rollout)
    target = z[:, 6:] - past[:, 5:6]
    count = batches(table["starts"][:, 0], pilot)[0][0]
    scale = vm.fit_scale(actual.subset(slice(count)), target[:count])
    options, _ = reflected(table["actions"][:, 5:], table["statistics"])
    u = torch.as_tensor(options, device=device)
    predictions = []
    examples = []
    for candidate in u.unbind(1):
        w = torch.cat([source.imagine(model, past[j:j+128], applied[j:j+128], candidate[j:j+128])
                       for j in range(0, len(z), 128)])
        predictions.append(w)
        examples.append(vm.prepare(vm.context(past, applied, priors, candidate, w), scale))
    panel = vm.Context(*(torch.stack(k, 1) for k in zip(*examples, strict=True)))
    return Prepared(scale, vm.prepare(actual, scale), panel, torch.stack(predictions, 1),
                    past[:, -1], target)


def update(net, optimizer, x: vm.Context, y: torch.Tensor, rows: np.ndarray,
           initial: bool) -> np.ndarray:
    """Take exactly one registered schedule using only opened training labels."""
    check(int(rows.max()) < len(y) and rows.min() >= 0 and len(x.current) == len(y), "Future update")
    net.train()
    ids = torch.as_tensor(rows, device=y.device)
    values = []
    for j, index in enumerate(ids.unbind(0)):
        step = .0002 + (.0004 * (1. + math.cos(math.pi * j / (len(rows) - 1))) if initial else 0.)
        for g in optimizer.param_groups:
            g["lr"] = step
        optimizer.zero_grad(set_to_none=True)
        estimate = net(x.subset(index))
        loss = (estimate - y[index]).square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        values.append(torch.stack((loss.detach(), norm.detach())))
    result = torch.stack(values).cpu().numpy()
    check(np.isfinite(result).all(), "Nonfinite update")
    return result


@torch.no_grad()
def submit(net, fixed, factual: vm.Context, panel: vm.Context, scale: torch.Tensor) -> dict:
    """No labels or goal, one row and one candidate at a time in the logical data flow."""
    net.eval()
    versions = [(net.arm, net, "keep")]
    if net.arm == "ring":
        versions.extend((name, net, name) for name in vm.INTERVENTIONS)
        versions.append(("fixed", fixed, "keep"))
    flat = vm.Context(*(v.flatten(0, 1) for v in panel))
    outputs = {}
    for name, m, mode in versions:
        prediction = m(factual, mode) * scale
        choices = (m(flat, mode)[:, -1] * scale).view(len(prediction), 4, vm.VISUAL)
        outputs[name] = prediction.cpu().numpy()
        outputs[name + "_choices"] = choices.cpu().numpy()
    return outputs


def run_one(data: Prepared, ids: np.ndarray, seed: int, arm: str, args, cache: Path) -> dict:
    torch.manual_seed(11723 + seed)
    net = vm.Predictor(arm).to("cuda:0")
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, foreach=False)
    steps = schedule(ids, seed, args.pilot)
    groups = batches(ids, args.pilot)
    train_size = groups[0][0]
    x, t, scale = data.observed, data.target, data.scale.target
    trace = [update(net, opt, x.subset(slice(train_size)), t[:train_size]/scale, steps[0], True)]
    frozen = copy.deepcopy(net).eval().requires_grad_(False) if arm == "ring" else None
    records = []
    for batch, (i, j) in enumerate(groups):
        folder = cache / str(batch)
        weights = archive.retain(folder / "before.npz", archive.state(net), args.verify)
        predictions = submit(net, frozen, x.subset(slice(i, j)), data.options.subset(slice(i, j)), scale)
        check(all(np.isfinite(v).all() for v in predictions.values()), "Invalid video predictions")
        sig = archive.retain(folder / "predictions.npz", predictions, args.verify)
        # Only after the group's complete candidate and factual submissions are durable.
        trace.append(update(net, opt, x.subset(slice(j)), t[:j]/scale, steps[batch+1], False))
        records.append(dict(first=i, stop=j, weights=weights, outputs=sig))
    final = archive.retain(cache / "final.npz", archive.state(net), args.verify)
    losses = archive.retain(cache / "training.npz",
                            {str(k): v for k, v in enumerate(trace)}, args.verify)
    return dict(seed=seed, arm=arm, schedule=[digest(a) for a in steps], updates=losses, batches=records,
                final=final, parameters=sum(p.numel() for p in net.parameters()))


def main() -> None:
    args = options()
    gpu = source.visual.setup()
    folder, cache = paths(args.pilot)
    design, table, videos = inputs(args.pilot, gpu)
    seal(folder / "design.json", design, False)
    model = source.model()
    reports = {}
    for view in source.VIEWS:
        data = prepare(model, videos[view], table, args.pilot)
        world = archive.retain(cache / view / "candidates.npz",
                               dict(rollout=data.rollout.cpu().numpy()), args.verify)
        fits = {}
        for seed in design["seeds"]:
            for arm in vm.ARMS:
                key = f"{seed}-{arm}"
                path = folder / view / (key + ".json")
                if args.resume and (path.with_suffix(".verified.json") if args.verify else path).exists():
                    row = signed(path) if args.verify else read(path)
                    check(row["design"] == sha(folder / "design.json"), "Different training receipt")
                else:
                    row = run_one(data, table["starts"][:, 0], seed, arm, args, cache / view / key)
                    row["design"] = sha(folder / "design.json")
                    seal(path, row, args.verify)
                fits[key] = sha(path)
                print("Submitted prequential", view, key, len(row["batches"]), flush=True)
        reports[view] = dict(candidate=world, fits=fits)
    check(design == inputs(args.pilot, gpu)[0], "Data changed")
    seal(folder / "submitted.json", dict(design=sha(folder / "design.json"), views=reports), args.verify)


if __name__ == "__main__":
    main()
