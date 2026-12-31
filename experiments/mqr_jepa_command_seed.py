"""Fit a no-extra-parameter prefix for the public INTACT motion adapter."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_motion_content as previous
from experiments import mqr_jepa_rgb_content as rgb
from mqr.jepa import command_seed as seed

old, sha, fit = previous.train, previous.sha, previous.fit
OUT, CACHE = old.clips.OUT/"command_seed", old.clips.CACHE/"command_seed"
B = old.BATCH


def paths(pilot: int) -> tuple[Path, Path]:
    return (CACHE/f"pilot{pilot}",)*2 if pilot else (OUT, CACHE/"native")


def design(gpu: str, pilot: int) -> dict:
    files = (Path(__file__), Path(seed.__file__), Path(previous.__file__), Path(rgb.__file__),
             ROOT/"analysis/mqr_jepa_command_seed.py", ROOT/"analysis/mqr_jepa_command_seed_protocol.md",
             ROOT/"test_mqr_jepa_command_seed.py", old.OUT/"training.json", previous.checked.OUT)
    return dict(gpu=gpu, pilot=pilot, code={**old.design()["code"],
                **{str(p.relative_to(ROOT)):sha(p) for p in files}},
                methods=list(seed.METHODS), primary="ring", weights=list(TRAIN[:1] if pilot else TRAIN),
                source=4096, shuffle=86513, epochs=4, batch=B, seed=541907,
                optimizer=old.design()["optimizer"], auxiliary=False, tolerance=2.e-5)


def network(w: int, name: str, device: str) -> seed.CommandMemory:
    check(w in TRAIN and name in seed.METHODS, "Unknown weight or memory")
    torch.manual_seed(old.SEED + w)
    net = seed.CommandMemory(name).to(device)
    check(sum(p.numel() for p in net.parameters()) == 31264, "Unexpected parameter count")
    return net


def data_for(w: int, panel: dict, raw: dict, pilot: int) -> tuple:
    z, u, previous_u = old.samples(w, "fit", panel, raw, bool(pilot), fit.DEVICE)
    check(z.shape == (B if pilot else 4096, 8, 192) and u.shape == previous_u.shape == (*z.shape[:2], 10)
          and torch.equal(u[:, :-1], previous_u[:, 1:]), "Unaligned action history")
    return z, u, previous_u[:, 0].contiguous()


def sources(data: tuple, ids: list) -> dict:
    return dict(**{k:digest(v.detach().cpu().numpy()) for k,v in zip(
        ("projected", "actions", "prior"), data, strict=True)}, order=digest(torch.cat(ids).numpy()))


def fit_one(w: int, model, name: str, data: tuple, ids: list, expected: torch.Tensor,
            cache: Path, verify: bool) -> dict:
    net = network(w, name, fit.DEVICE)
    z, u, p = data
    check(z.device == torch.device("cuda:0"), "Fit on physical 0 only")
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False)
    initial = fit.hashes(net)
    before = old.wiring(model, net.for_history(p[:B]), z[:B], u[:B], expected)
    check(before["same"], "Non-neutral predictor")
    trace = []
    for j, index in enumerate(ids):
        idx = index.to(z.device)
        view = net.for_history(p[idx])
        entry = old.update(model, view, z[idx], u[idx], torch.zeros_like(z[idx, 1:]), False, optimizer)
        trace.append(dict(order=digest(index.numpy()), **entry))
        if (j+1) % 64 == 0:
            print("Checked command conditioning", w, name, j+1, flush=True)
    after = old.wiring(model, net.for_history(p[:B]), z[:B], u[:B], expected)
    check(not after["same"], "Inactive reader")
    grad = old.history_gradient(model, net.for_history(p[:B]), z[:B], u[:B])
    check(np.isfinite(grad) and grad > 0., "Missing recurrent influence")
    saved = fit.retain(cache/f"{w}-{name}.npz", fit.state(net), verify)
    check(saved == fit.hashes(net) and all((saved[k] == v) == k.endswith(".initial")
                                           for k,v in initial.items()), "Changed fit or dormant layer")
    mode = "plain_" + net.kind
    return dict(name=mode, weight=w, kind=net.kind, auxiliary=False, initial=initial, final=saved,
                trace=trace, before=before, after=after, parameters=31264, history_gradient=grad)


def restore(root: Path, cache: Path, w: int, name: str, book: dict) -> tuple:
    file = root/f"{w}-{name}.json"
    check(sha(file) == book["weights"][str(w)]["fits"][name], "Changed command model")
    record = read(file)
    state = fit.retrieve(cache/f"{w}-{name}.npz", record["final"])
    net = network(w, name, fit.DEVICE)
    net.load_state_dict({k:torch.tensor(v) for k,v in state.items()})
    check(record["weight"] == w and record["name"] == "plain_" + net.kind
          and fit.hashes(net) == record["final"], "Wrong model for this arm")
    return net.eval().requires_grad_(False), record


def train(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    root, cache = paths(args.pilot)
    config = design(gpu, args.pilot)
    old.clips.save(root/"design.json", config, args.verify)
    inputs, raw, _ = old.history.training()
    prior = previous.trained(gpu)
    book = dict(design=sha(root/"design.json"), weights={})
    with sdpa_kernel_context("math"):
        for w in config["weights"]:
            panel = inputs["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            frozen = fit.hashes(model)
            data = data_for(w, panel, raw, args.pilot)
            z, u, _ = data
            ids = old.batches(w, bool(args.pilot))
            entry = book["weights"][str(w)] = dict(**sources(data, ids), fits={})
            source = prior["weights"][str(w)]
            if not args.pilot:
                check(all(source[k] == entry[k] for k in ("actions", "projected", "order")),
                      "Fit no longer matches the previous samples")
            expected = old.original_roll(model, z[:B, 0], u[:B, :7])
            common = {}
            for name in seed.METHODS:
                file = root/f"{w}-{name}.json"
                marker = root/("second" if args.verify else "first")/file.name
                if args.resume and marker.exists():
                    check(read(marker) == dict(design=book["design"], record=sha(file)), "Invalid resume")
                    item = read(file)
                    fit.retrieve(cache/f"{w}-{name}.npz", item["final"])
                else:
                    item = fit_one(w, model, name, data, ids, expected, cache, args.verify)
                    if name == "empty" and not args.pilot:
                        original, _ = old.parameters(w, "plain_ring", prior)
                        check(item == original, "Empty memory did not reproduce plain_ring")
                    old.clips.save(file, item, args.verify)
                    old.clips.save(marker, dict(design=book["design"], record=sha(file)), False)
                trainable = {k:v for k,v in item["initial"].items() if not k.endswith(".initial")}
                check(common.setdefault("weights", trainable) == trainable and
                      common.setdefault("frozen", item["before"]) == item["before"] and
                      not any(p.grad is not None for p in model.parameters()) and fit.hashes(model) == frozen,
                      "Different initial model, frozen prediction, or changed backbone")
                entry["fits"][name] = sha(file)
                print("Submitted command conditioning", w, name, flush=True)
            del model, z, u, data
            gc.collect()
            torch.cuda.empty_cache()
    check(design(gpu, args.pilot) == config, "Updated design")
    rgb.seal(root/"training.json", book, args.verify)
    print("Verified command memory training", len(book["weights"]), flush=True)


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.pilot < 0:
        parser.error("Nonnegative version required")
    return args


if __name__ == "__main__":
    train(options())
