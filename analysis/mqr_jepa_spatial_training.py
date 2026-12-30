"""Independent checks for spatial pooling, cached ViT gradients, rolling displacement and provenance."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dctn
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rgb_training as original
from analysis import mqr_jepa_motion_training as recurrence
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_spatial_training as run

sha, old, storage = run.sha, run.old, run.storage


def pooled(tokens: np.ndarray, spatial: bool) -> np.ndarray:
    """FP64 DCT and a grouped even-minus-odd reduction, independent of the torch implementation."""
    check(tokens.ndim == 3 and tokens.shape[1:] == (257, 192) and np.isfinite(tokens).all(),
          "Bad image tokens")
    x = tokens.astype(float)
    if spatial:
        values = x.reshape(len(x), 257, 3, 32, 2).sum(-2)
        values = (values[..., 0] - values[..., 1])/8.
        grid = dctn(values[:, 1:].reshape(-1, 16, 16, 3), axes=(1, 2), norm="ortho")
        grid[:, 0, 0] = values[:, 0]
        y = grid[:, :8, :8].transpose(0, 3, 1, 2).reshape(len(x), 192)
    else:
        y = x[:, 0]
    return y / np.sqrt(np.mean(y**2, axis=1, keepdims=True) + .0001)


def check_trace(record: dict, name: str, w: int) -> dict:
    spec = run.RECIPES[name]
    check(record["seed"] == w and record["name"] == name and record["base"] == 20947778
          and record["memory"] == (0 if spec.memory == "frozen" else 31264)
          and set(record["snapshots"]) == {"0", "32", "64", "128"}, "Wrong spatial fit metadata")
    order = torch.randperm(4096, generator=torch.Generator().manual_seed(117043+w)).reshape(128, 32)
    worst, norms = 0., 0.
    peak, memory = {}, {}
    for i, (idx, row) in enumerate(zip(order, record["trace"], strict=True)):
        check(row["step"] == i and row["seed"] == 93001 + w*1024 + i
              and row["index"] == digest(idx.numpy()) and
              set(row["signatures"]) == {"h", "z", "adjacent", "roll", "grad"}
              and all(len(v) == 64 for v in row["signatures"].values()), "Wrong batch or rollout")
        x = row["values"]
        actor = .10*x["local"] + .05*x["goal"]
        anchor = x["encoder"] + x["projector"] if spec.anchor else 0.
        total = anchor + .02*x["sigreg"] + (x["single"] + x["roll"])/2 + x["intent"]
        gap = abs(total-x["loss"])/(1.+abs(total))
        check(abs(actor-x["intent"]) <= .012*(1+abs(actor)) and gap < 2.e-6 and
              np.isfinite(list(x.values())).all(), "Wrong displacement objective")
        worst = max(worst, gap)
        parts = row["gradients"]
        check(set(parts) == {"encoder", "projection", "predictor", "output", "actor", "action", "memory"}
              and all(v >= 0 for v in parts.values()) and np.isfinite(row["norm"]) and row["norm"] > 0,
              "Invalid norm")
        check(abs(row["clip"] - min(1., 1./(row["norm"]+1.e-6))) < 2.e-7, "Incorrect global clipping")
        check((i > 0 and not row["shared"]) or (not i and set(row["shared"]) == {"before", "after"}
              and all(len(v) == 64 for v in row["shared"].values())), "Bad shared update record")
        expected = set() if spec.memory == "frozen" else {
            "recurrent."+s for s in ("input.weight", "input.bias", "cell.weight_ih", "cell.bias_ih",
                                    "cell.weight_hh", "cell.bias_hh", "output.weight")}
        check(set(row["memory"]) == expected and all(v >= 0. for v in row["memory"].values())
              and np.isclose(np.linalg.norm(list(row["memory"].values())), parts["memory"], rtol=1.e-5),
              "Unaccounted memory parameters")
        for k, v in row["memory"].items():
            memory[k] = max(memory.get(k, 0.), v)
        norm = np.linalg.norm(list(parts.values()))
        err = abs(row["norm"] - norm)/max(norm, 1.)
        check(err < 1.e-5, "Components do not cover the clipped gradient")
        norms = max(norms, err)
        for k, v in parts.items():
            peak[k] = max(peak.get(k, 0.), v)
    check({k for k, v in peak.items() if v <= 0} == ({"memory"} if spec.memory == "frozen" else set()),
          "Inactive training component")
    check(all(v > 0. for v in memory.values()), "Untrained memory submodule")
    return dict(objective=worst, norm=norms, peak=peak, memory=memory,
                shared=record["trace"][0]["shared"], clip=record["trace"][0]["clip"])


def initial(w: int, name: str, data: dict, pilot: bool) -> dict:
    """Independently decode the input features and compare the first complete batch gradient."""
    supplied = run.build(w, name, run.DEVICE)
    model, net, _ = supplied
    reg = old.regularizer().to(run.DEVICE).output_regularizer
    if not pilot:
        snap = read(run.OUT / f"s{w}-{name}.json")["snapshots"]["0"]
        check(snap == {str(i)+"."+k: v for i, m in enumerate((model, net))
                       for k, v in storage.hashes(m).items()}, "Not the original random initialization")
    ids = torch.arange(32) if pilot else old.order(w)[0]
    x, u, previous, target = old.batch(data, ids, run.DEVICE)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        leaf = old.visual.encode_detached(model.encoder, x, old.MICRO)
        with torch.no_grad():
            patches = model.encoder.vit(x.flatten(0, 1)[:16], interpolate_pos_encoding=True).last_hidden_state
    expected = pooled(patches.float().cpu().numpy(), run.RECIPES[name].spatial)
    difference = float(np.max(abs(expected-leaf.detach().flatten(0, 1)[:16].cpu().numpy())))
    check(difference < 1.e-4, "Changed cosine pooling")
    torch.manual_seed(93001+1024*w)
    loss, output, stats = run.heads(supplied, reg, name, leaf, u, previous, target)
    check(torch.equal(output["z"], leaf) and torch.equal(output["adjacent"], leaf[:, :-1])
          and torch.equal(output["roll"], leaf[:, :1].expand(-1, 5, -1)), "Nonneutral initial operator")
    immediate = (leaf[:, 1:] - leaf[:, :-1]).square().mean()
    roll = (leaf[:, 1:6] - leaf[:, :1]).square().mean()
    check(torch.equal(immediate, stats["single"]) and torch.equal(roll, stats["roll"]),
          "Unexpected initial displacement loss")
    loss.backward()
    hashes = {k: digest(v.detach().float().cpu().numpy()) for k, v in
              dict(h=leaf, grad=leaf.grad, **output).items()}
    if not pilot:
        check(hashes == read(run.OUT / f"s{w}-{name}.json")["trace"][0]["signatures"],
              "Changed original network or first gradients")
    count = original.verify_encoder(model, x, leaf.grad)
    return dict(spatial_error=difference, tensors=count, first=hashes)


@torch.no_grad()
def deployment(modules: tuple, name: str, data: dict) -> dict:
    model, net, _ = modules
    model.eval()
    net.eval()
    x, u, *_ = old.batch(data, torch.arange(32), run.DEVICE)
    pixels = x[:, 0].contiguous()
    tokens = model.encoder.vit(pixels, interpolate_pos_encoding=True).last_hidden_state
    h = old.visual.extract(model.encoder, pixels)
    diff = float(np.max(abs(pooled(tokens.cpu().numpy(), run.RECIPES[name].spatial) - h.cpu().numpy())))
    check(diff < 1.e-4, "Deployment image projection changed")
    start = model.projector(h)
    sequence = u[:, :5].contiguous()
    ar = run.spatial.rollout(model, net, start, sequence)
    expected = net.imagine(model, start, sequence)
    check(torch.equal(ar, expected), "The training and deployment autoregressions use different windows")
    check(not torch.equal(ar, start[:, None].expand_as(ar)), "Untrained predictor")
    if net.kind != "frozen":
        check(not torch.equal(ar, net.imagine(model, start, sequence, "off")), "Silent correction")
    detail = recurrence.correction(model, start, sequence, ar, storage.state(net), net.kind, "keep")
    for i in (1, 3):
        changed = sequence.clone()
        changed[:, i:] *= -2.
        audit = run.spatial.rollout(model, net, start, changed)
        check(torch.equal(ar[:, :i], audit[:, :i]), "Future action leakage")
    return dict(spatial_error=diff, correction=detail)


def pilot_deployment(w: int, name: str, data: dict) -> dict:
    probe = run.build(w, name, run.DEVICE)
    run.fit_one(w, name, data, False, True, probe=probe)
    return deployment(probe, name, data)


def audit(args) -> None:
    gpu = old.bind()
    from sdpa_policy import sdpa_kernel_context

    data = run.samples(gpu, args.pilot)
    if not args.pilot:
        book = run.inputs.verified(run.OUT / "training.json")
        check(read(run.OUT / "design.json") == run.design(gpu) and
              book["design"] == sha(run.OUT / "design.json") and set(book["receipts"]) == set(map(str, TRAIN)),
              "Invalid training sources")
    results = {}
    with sdpa_kernel_context("math"):
        for w in (TRAIN[:1] if args.pilot else TRAIN):
            by_seed = results[str(w)] = {}
            if not args.pilot:
                check(set(book["receipts"][str(w)]) == set(run.RECIPES), "Missing recipes")
            groups, shared = {}, {}
            for name, rule in run.RECIPES.items():
                entry = by_seed[name] = {}
                key = (rule.spatial, rule.anchor)
                if args.pilot:
                    entry["final"] = pilot_deployment(w, name, data)
                else:
                    file = run.OUT / f"s{w}-{name}.json"
                    check(sha(file) == book["receipts"][str(w)][name], "Missing fit")
                    for attempt in (False, True):
                        check(run.completed(w, name, attempt, True), "Incomplete training receipt")
                    entry["fit"] = check_trace(read(file), name, w)
                    before = entry["fit"]["shared"]["before"]
                    check(before == shared.setdefault(key, before), "Initial common gradients differ")
                    entry["final"] = deployment(run.restore(w, name, 128, book), name, data)
                details = initial(w, name, data, args.pilot)
                check(details["first"] == groups.setdefault(key, details["first"]), "Initial gradients differ")
                entry["initial"] = details
                gc.collect()
                torch.cuda.empty_cache()
                print("Rebuilt spatial training", w, name, flush=True)
    if not args.pilot:
        check(book == run.inputs.verified(run.OUT / "training.json") and
              read(run.OUT / "design.json") == run.design(gpu), "Updated while verifying")
        run.inputs.seal(run.OUT / "checks.json", dict(fit=sha(run.OUT / "training.json"),
                        grid=results), args.verify)
    print("Verified spatial fits", len(results), len(run.RECIPES), flush=True)


if __name__ == "__main__":
    audit(run.options())
