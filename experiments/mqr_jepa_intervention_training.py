"""Fit order-sensitive residuals to frozen JEPA trajectories in paired physical data."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intervention_tokens as checked
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import intervention_memory as memory

fit, sha, clips = checked.fit, checked.sha, checked.run.clips
OUT, CACHE = checked.OUT, checked.CACHE
TRAINING = OUT/"training.json"
SEED, SHUFFLE, EPOCHS, PAIRS = 87211, 97531, 8, 32
RECIPES = {**{k: (k, "paired") for k in memory.KINDS},
           **{loss+"_"+k: (k, loss) for k in ("ring", "gru") for loss in ("uniform", "own")}}
PRIMARY = "ring"
SAVED = (0, 1, 511, 512)


def design(gpu: str) -> dict:
    files = [Path(__file__), Path(memory.__file__), Path(checked.__file__),
             ROOT/"analysis/mqr_jepa_intervention_training.py",
             ROOT/"analysis/mqr_jepa_intervention_reference.py",
             ROOT/"test_mqr_jepa_intervention_memory.py",
             ROOT/"test_mqr_jepa_intervention_training.py",
             ROOT/"analysis/mqr_jepa_intervention_training_protocol.md",
             OUT/"tokens.json", OUT/"tokens_replay.json", ROOT/"mqr/jepa/zero_fusion.py"]
    return dict(gpu=gpu, seed=SEED, shuffle=SHUFFLE, epochs=EPOCHS, pairs=PAIRS,
                optimizer="AdamW", lr=.001, decay=.001, clip=1., width=64,
                recipes={k: list(v) for k, v in RECIPES.items()}, primary=PRIMARY,
                saved=list(SAVED), code={str(p.relative_to(ROOT)): sha(p) for p in files})


def order(w: int, *, count: int = 4096, pairs: int = PAIRS, epochs: int = EPOCHS) -> torch.Tensor:
    """Keep both command sources and all eight branches of every pair in a single batch."""
    if w not in TRAIN or min(count, pairs, epochs) < 1 or count % (2 * pairs):
        raise ValueError("Fit batches must contain complete pairs")
    generator = torch.Generator().manual_seed(SHUFFLE+w)
    ids = torch.stack([torch.randperm(count//2, generator=generator) for _ in range(epochs)])
    return torch.stack((2*ids, 2*ids+1), -1).reshape(-1, 2*pairs)


def batch(inputs: tuple, ids: torch.Tensor, loss: str) -> tuple:
    if loss not in memory.LOSSES:
        raise ValueError("Unsupported fit recipe")
    result = []
    for tensor in inputs:
        x = tensor.index_select(0, ids)
        if loss == "own":
            x = x[:, :1].expand_as(x)
        result.append(x.flatten(0, 1))
    return tuple(result)


def tensors(data: dict, device: str) -> tuple:
    """Only past commands, the published starting codes, nominal trajectory, and training y."""
    values = [torch.as_tensor(data[k], device=device) for k in ("start", "frozen", "commands", "truth")]
    values[-1] = values[-1][:, :, 1:].contiguous()
    return tuple(values)


def build(w: int, method: str, scales: torch.Tensor, device: str) -> memory.InterventionMemory:
    if w not in TRAIN or method not in RECIPES:
        raise ValueError("Incorrect trainer or method")
    torch.manual_seed(SEED+w)
    net = memory.InterventionMemory(RECIPES[method][0], scales.detach().cpu())
    check(sum(p.numel() for p in net.parameters()) == 99392, "Parameter mismatch")
    return net.to(device)


def update(net, data: tuple, loss: str, optimizer) -> tuple:
    z, p, u, y = data
    optimizer.zero_grad(set_to_none=True)
    predicted = net(z, p, u).prediction
    value, mse, cross = memory.objective(predicted.unflatten(0, (-1, 4)), y.unflatten(0, (-1, 4)),
                                          net.scale, loss)
    value.backward()
    params = list(net.parameters())
    check(all(p.grad is not None for p in params), "Untrained part of the proposal")
    measures = [value.detach(), mse, cross, *(p.grad.norm() for p in params)]
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True, foreach=False)
    optimizer.step()
    return torch.stack([*measures, norm]), predicted.detach()


def folder(w: int, method: str) -> Path:
    return CACHE/"training"/f"{w}-{method}"


def train_one(w: int, method: str, data: tuple, ids: torch.Tensor, scale: torch.Tensor,
              verify: bool, pilot: bool) -> dict:
    net = build(w, method, scale, data[0].device)
    loss = RECIPES[method][1]
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False, fused=False)
    steps = {}
    metrics = []
    base = folder(w, method)
    for i, indices in enumerate(ids):
        if i in SAVED and not pilot:
            steps[str(i)] = fit.retain(base/f"state-{i}.npz", fit.state(net), verify)
        sample = batch(data, indices, loss)
        stats, output = update(net, sample, loss, optimizer)
        if i == 0:
            check(torch.equal(output, sample[1]), "Initial calibration perturbed the actor")
        metrics.append(stats)
    values = torch.stack(metrics).cpu().numpy()
    check(np.isfinite(values).all() and np.all(values[0, 3:-2] == 0.)
          and values[0, -2] > 0. and values[1, 3:-2].max() > 0., "Invalid optimizer signal")
    if pilot:
        return dict(updates=len(values))
    check(len(values) == 512, "Incomplete fit")
    steps["512"] = fit.retain(base/"state-512.npz", fit.state(net), verify)
    return dict(weights=steps, measurements=fit.retain(base/"progress.npz", dict(values=values), verify),
                fields=["loss", "mse", "interaction", *dict(net.named_parameters()), "total"])


def inputs(w: int, book: dict, pilot: bool) -> tuple:
    data = checked.inputs(w, book)
    if pilot:
        return {k: v[:64] for k, v in data.items()}, order(w, count=64, epochs=2)
    return data, order(w)


def run(args) -> None:
    gpu = fit.bind()
    reference = {} if args.pilot else design(gpu)
    book = checked.training(gpu)
    if not args.pilot:
        clips.save(OUT/"training_design.json", reference, args.verify)
    report = dict(design=reference, weights={})
    for w in TRAIN[:1] if args.pilot else TRAIN:
        arrays, schedule = inputs(w, book, args.pilot)
        data = tensors(arrays, fit.DEVICE)
        scale = memory.units(data[0][:, 0], data[1][:, 0], data[3][:, 0])
        beta = memory.scale_fit(data[1], data[3])
        runs = {}
        ids = schedule.to(fit.DEVICE)
        for method in RECIPES:
            runs[method] = train_one(w, method, data, ids, scale, args.verify, args.pilot)
            print("Checked interaction fit", w, method, len(ids), flush=True)
        report["weights"][str(w)] = dict(methods=runs, units=scale.tolist(), beta=beta.tolist(),
                                          order=digest(schedule.numpy()))
        del data, arrays, ids
        torch.cuda.empty_cache()
    if not args.pilot:
        check(reference == design(gpu) and book == checked.training(gpu), "Changed training inputs")
        clips.save(TRAINING, report, args.verify)
        if args.verify:
            clips.save(OUT/"training.verified.json", dict(record=sha(TRAINING)), False)
    print("Verified interaction training", len(report["weights"]), len(RECIPES), flush=True)


def options(description: str):
    cli = argparse.ArgumentParser(description=description)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    run(options(__doc__))
