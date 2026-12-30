"""Audit fitted intervention calibrators from saved training samples and optimizer records."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intervention_reference as independent
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intervention_training as run

fit, sha, OUT = run.fit, run.sha, run.OUT
REPORT = OUT/"training_replay.json"


def read_training(gpu: str) -> dict:
    book = read(run.TRAINING)
    check(book["design"] == run.design(gpu) == read(OUT/"training_design.json") and
          read(OUT/"training.verified.json") == dict(record=sha(run.TRAINING)) and
          set(book["weights"]) == set(map(str, TRAIN)) and
          all(set(x["methods"]) == set(run.RECIPES) for x in book["weights"].values()),
          "Changed or incomplete calibration fit")
    return book


def verified(gpu: str) -> dict:
    data = read_training(gpu)
    report = read(REPORT)
    check(report["training"] == sha(run.TRAINING) and read(OUT/"training_replay.verified.json") ==
          dict(record=sha(REPORT)) and set(report["weights"]) == set(data["weights"]) and
          all(set(row) == set(run.RECIPES) for row in report["weights"].values()), "Unverified fit")
    return data


def restore(w: int, name: str, book: dict, device: str) -> torch.nn.Module:
    panel = book["weights"][str(w)]
    info = panel["methods"][name]["weights"]["512"]
    raw = fit.retrieve(run.folder(w, name)/"state-512.npz", info)
    net = run.build(w, name, torch.tensor(panel["units"], dtype=torch.float32), device)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in raw.items()}, strict=True)
    return net.requires_grad_(False).eval()


def plan(w: int, n: int, pilot: bool) -> torch.Tensor:
    generator = torch.Generator().manual_seed(w + 97531)
    indices = []
    for _ in range(2 if pilot else 8):
        order = torch.randperm(n//2, generator=generator)
        batch = 32 if n >= 64 else n//2
        for row in order.split(batch):
            indices.append((2*row[:, None] + torch.arange(2)).flatten())
    return torch.stack(indices)


def independent_input(arrays: dict, indices: torch.Tensor, own: bool) -> tuple:
    """Independent extraction and explicit recovery of the branch axis and target offset."""
    result = []
    for k in ("start", "frozen", "commands", "truth"):
        x = arrays[k][indices.numpy()]
        if k == "truth":
            x = x[:, :, 1:]
        if own:
            x = np.repeat(x[:, [0]], 4, axis=1)
        result.append(torch.from_numpy(x).flatten(0, 1))
    return tuple(result)


def constants(arrays: dict) -> tuple:
    """Independent training scales and best linear rescaling of the order responses."""
    z, p, y = (arrays[k] for k in ("start", "frozen", "truth"))
    y = y[:, :, 1:]
    dx = np.diff(np.concatenate((z[:, :1], p[:, 0]), 1), axis=1)
    unit = [max(1.e-6, float(np.sqrt(np.mean(x.astype(float)**2))))
            for x in (z[:, 0], p[:, 0], dx, p[:, 0]-y[:, 0])]
    x, t = [np.einsum("j,ijkt->ikt", [1., -1., -1., 1.], a.astype(float)) for a in (p, y)]
    d = np.sum(x*x, axis=(0, 2))
    beta = np.divide(np.sum(x*t, axis=(0, 2)), d, out=np.ones(5), where=d > 1.e-25)
    return unit, beta.tolist()


def gradient(net: torch.nn.Module, sample: tuple, loss: str, expected: np.ndarray) -> dict:
    """Independent FP64 forward, parameter gradient and state checks for one update."""
    z, p, u, y = [x.double() for x in sample]
    names = list(dict(net.named_parameters()))
    params = {k: v.detach().double().clone().requires_grad_(k in names) for k, v in net.state_dict().items()}
    output, h = independent.predict(z, p, u, params, net.kind)
    value, mse, cross = independent.energy(output, y, params["scale"][-1], loss == "paired")
    derivatives = torch.autograd.grad(value, [params[k] for k in names])
    sizes = torch.stack([x.norm() for x in derivatives])
    numbers = [value.item(), mse.item(), cross.item(), *sizes.tolist(), sizes.norm().item()]
    check(np.allclose(numbers, expected, rtol=3.e-4, atol=2.e-6), "Signed optimizer gradients differ")
    with torch.no_grad():
        actual = net(*sample[:3])
        discrepancy = float((actual.prediction - output).abs().max())
        states = float((actual.memory - h).abs().max())
        check(discrepancy < 1.e-4 and states < 1.e-4, "Discrepant recurrence or projection")
        z0, path, actions = sample[:3]
        check(torch.equal(actual.prediction, net(z0, path, actions, "cut").prediction)
              and torch.equal(net(z0, path, actions, "off").prediction, path), "Bad intervention")
        moved = actions.clone()
        moved[:, 4] += 2.
        moved[1:] = -moved[1:]
        alt = net(z0, path, moved)
        check(torch.equal(alt.prediction[0, :4], actual.prediction[0, :4]), "Branch or future leakage")
        if net.kind in ("plane", "ring", "closed", "instant"):
            check(float((h.norm(dim=-1)-params["origin"].norm()).abs().max()) < 1.e-10,
                  "Invalid rotation norm")
    return dict(value=discrepancy, state=states, measures=float(np.max(abs(np.asarray(numbers)-expected))))


def method(arrays: dict, w: int, name: str, indices: torch.Tensor, units: list, info: dict | None) -> dict:
    net = run.build(w, name, torch.tensor(units), "cpu")
    loss = run.RECIPES[name][1]
    params = list(dict(net.named_parameters()))
    if info is not None:
        check(set(info["weights"]) == {"0", "1", "511", "512"} and info["fields"] ==
              ["loss", "mse", "interaction", *params, "total"], "Different optimizer columns")
        root = run.folder(w, name)
        snapshots = {int(i): fit.retrieve(root/f"state-{i}.npz", entry) for i, entry in info["weights"].items()}
        measures = fit.retrieve(root/"progress.npz", info["measurements"])["values"]
        check(fit.hashes(net) == info["weights"]["0"] and measures.shape == (512, len(params)+4)
              and np.isfinite(measures).all() and np.all(measures >= 0.), "Initialization or fit error")
        expression = measures[:, 1] + (.25 * measures[:, 2] if loss == "paired" else 0.)
        check(np.allclose(measures[:, 0], expression / snapshots[0]["scale"][3]**2, rtol=2.e-6)
              and np.allclose(measures[:, -1], np.linalg.norm(measures[:, 3:-1], axis=1), rtol=2.e-6)
              and (loss != "own" or not measures[:, 2].any()), "Loss or gradient norm mismatch")
        for k in params:
            # Decoupled weight decay still runs on an exactly zero gradient.
            first = snapshots[0][k] * np.float32(1. - .001 * .001)
            check(np.array_equal(first, snapshots[1][k]) == (k != "output.weight")
                  and not np.array_equal(snapshots[511][k], snapshots[512][k]), "Wrong trainable signal")
        for k in ("origin", "scale"):
            check(all(np.array_equal(snapshots[0][k], x[k]) for x in snapshots.values()), "Mutated constant")
    else:
        optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False, fused=False)
    log = {}
    for i in (0, len(indices)-1):
        sample = independent_input(arrays, indices[i], loss == "own")
        if info is not None:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in snapshots[i].items()})
            expected = measures[i]
        else:
            before = fit.state(net)
            stats, _ = run.update(net, sample, loss, optimizer)
            after = fit.state(net)
            net.load_state_dict({k: torch.from_numpy(v) for k, v in before.items()})
            expected = stats.numpy()
        log[str(i)] = gradient(net, sample, loss, expected)
        if info is None:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in after.items()})
    return log


def audit(args) -> None:
    gpu = fit.bind()
    sources = run.checked.training(gpu)
    book = None if args.pilot else read_training(gpu)
    checked = {}
    torch.set_num_threads(1)
    for w in TRAIN[:1] if args.pilot else TRAIN:
        arrays = run.checked.inputs(w, sources)
        if args.pilot:
            arrays = {k: v[:64] for k, v in arrays.items()}
        unit, beta = constants(arrays)
        ids = plan(w, len(arrays["truth"]), args.pilot)
        if book is not None:
            panel = book["weights"][str(w)]
            check(panel["order"] == digest(ids.numpy()) and np.allclose(beta, panel["beta"], atol=1.e-10,
                  rtol=1.e-10) and np.array_equal(np.asarray(unit, np.float32), panel["units"]),
                  "Changed ordering, scalar baseline or normalization")
        evidence = checked[str(w)] = {}
        for name in run.RECIPES:
            info = None if args.pilot else panel["methods"][name]
            evidence[name] = method(arrays, w, name, ids, unit, info)
            print("Rebuilt intervention training", w, name, flush=True)
    if not args.pilot:
        check(book == read_training(gpu) and sources == run.checked.training(gpu), "Training evidence changed")
        clips = run.clips
        clips.save(REPORT, dict(training=sha(run.TRAINING), weights=checked), args.verify)
        if args.verify:
            clips.save(OUT/"training_replay.verified.json", dict(record=sha(REPORT)), False)
            verified(gpu)
    print("Verified intervention training gradients", len(checked), len(run.RECIPES), flush=True)


if __name__ == "__main__":
    audit(run.options(__doc__))
