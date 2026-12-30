"""Small-sample end-to-end INTACT image training with spatial and memory controls."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_rgb_content as inputs
from mqr.jepa import spatial_training as spatial

old, storage, sha = inputs.fit, inputs.storage, inputs.sha
OUT, CACHE = inputs.inputs.OUT / "spatial", inputs.inputs.CACHE / "spatial"
RECIPES, PRIMARY, DEVICE = spatial.RECIPES, spatial.PRIMARY, old.DEVICE
N, SNAPSHOTS = old.N, old.SNAPSHOTS


def design(gpu: str) -> dict:
    files = (Path(__file__), Path(spatial.__file__), Path(inputs.__file__), Path(old.__file__),
             ROOT / "analysis/mqr_jepa_spatial_training_protocol.md", ROOT / "analysis/mqr_jepa_spatial_training.py",
             ROOT / "analysis/mqr_jepa_motion_training.py", ROOT / "analysis/mqr_jepa_motion_reference.py",
             ROOT / "mqr/jepa/predictor_fusion.py", ROOT / "mqr/jepa/zero_fusion.py",
             ROOT / "test_mqr_jepa_spatial_training.py")
    return dict(gpu=gpu, original=inputs.TRAINING_DESIGN, primary=PRIMARY,
                code={**old.design(gpu)["code"], **{str(p.relative_to(ROOT)): sha(p) for p in files}},
                recipes={name: asdict(v) for name, v in RECIPES.items()}, snapshots=list(SNAPSHOTS),
                training=list(TRAIN), encoder_lr=.0001, heads_lr=.0005, n=N, batch=old.BATCH,
                micro=old.MICRO, residual=.25, roll=5, reference="fit only", objective="latent displacement")


def samples(gpu: str, pilot: bool) -> dict:
    plan, raw = inputs.registered(gpu)
    meta = read(old.inputs.OUT / "references.json")
    refs = storage.retrieve(old.inputs.CACHE / "references.npz", meta["arrays"])
    visible = old.inputs.raw_part(raw, "fit", pilot)
    n = len(visible["pixels"])
    check(meta["training"] == plan["windows"][:N] and refs["target"].shape == (N, 8, 192)
          and n == (old.clips.BATCH if pilot else N) and n >= old.BATCH, "Changed training support")
    if not pilot:
        check({k: old.inputs.signature(v) for k, v in visible.items()} == meta["inputs"], "Changed fit arrays")
    visible["target"] = refs["target"][:n]
    return visible


def build(w: int, name: str, device: str) -> tuple:
    spec = RECIPES[name]
    key = "intact" if spec.memory == "frozen" else "content_" + spec.memory
    model, net, cfg = old.build(w, key, device)
    spatial.configure(model, spec)
    check(net.kind == spec.memory and sum(p.numel() for p in model.parameters()) == 20947778
          and not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()),
          "Unexpected spatial model")
    return model, net, cfg


def heads(modules: tuple, reg: nn.Module, name: str, h: torch.Tensor, u: torch.Tensor,
          previous: torch.Tensor, target: torch.Tensor) -> tuple:
    import train

    model, net, cfg = modules
    check(h.shape == target.shape == (old.BATCH, 8, 192) and u.shape == previous.shape == (old.BATCH, 8, 10)
          and torch.equal(u[:, :-1], previous[:, 1:]) and not target.requires_grad, "Unaligned clip")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=h.is_cuda):
        z = model.projector(h.flatten(0, 1)).reshape_as(h)
        original = train.predict_adjacent_latents(model, z, model.action_encoder(u), 3)
        p = old.visual.adjacent(net, z, u, original)
        intent = train.paired_intent_action_loss(model, z, previous[:, :-1], u[:, :-1], cfg)
        predicted = spatial.rollout(model, net, z[:, 0], u[:, :5])
    single, roll = spatial.displacement(z, p, predicted)
    demand = reg(z.transpose(0, 1))
    encoder, projection = [(v - target).square().mean() for v in (h, z)]
    loss = .5*(single + roll) + .02*demand + intent["intent_loss"]
    if RECIPES[name].anchor:
        loss = loss + encoder + projection
    stats = dict(loss=loss, single=single, roll=roll, sigreg=demand, encoder=encoder, projector=projection,
                 local=intent["local_nll"], goal=intent["goal_nll"], intent=intent["intent_loss"])
    return loss, {"z": z, "adjacent": p, "roll": predicted}, stats


def optimize(model: nn.Module, net: nn.Module) -> torch.optim.AdamW:
    params = [{"params": model.encoder.parameters(), "lr": .0001},
              {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
                         + list(net.parameters()), "lr": .0005}]
    return torch.optim.AdamW(params, weight_decay=.001, foreach=False, fused=False)


def shared_hash(model: nn.Module, gradients: bool) -> str:
    """Commit every original parameter or pre-clip gradient without retaining a second model."""
    hasher = sha256()
    for name, p in model.named_parameters():
        v = p.grad if gradients else p
        hasher.update(name.encode())
        hasher.update(("none" if v is None else digest(v.detach().cpu().numpy())).encode())
    return hasher.hexdigest()


def trace(step: int, groups: tuple, h: torch.Tensor, outputs: dict, stats: dict, seed: int,
          x: torch.Tensor, optimizer: torch.optim.Optimizer) -> dict:
    """After the head backward, replay the full-batch gradient on exact image microslices."""
    model, net, _ = groups
    items = dict(h=h, **outputs, grad=h.grad)
    signatures = {k: digest(v.detach().float().cpu().numpy()) for k, v in items.items()}
    values = {k: float(v.detach()) for k, v in stats.items()}
    check(np.isfinite(list(values.values())).all() and torch.isfinite(h.grad).all(), "Nonfinite update")
    old.visual.replay_encoder(old.MixedVision(model.encoder), x, h, old.MICRO)
    parts = (("encoder", model.encoder), ("projection", model.projector), ("predictor", model.predictor),
             ("output", model.pred_proj), ("action", model.action_encoder), ("actor", model.intent_actor),
             ("memory", net))
    lengths = {}
    for k, component in parts:
        gradients = [v.grad.detach().float().norm() for v in component.parameters() if v.grad is not None]
        lengths[k] = float(torch.stack(gradients).norm()) if gradients else 0.
    memory = {k: float(v.grad.detach().norm()) for k, v in net.named_parameters() if v.grad is not None}
    before = shared_hash(model, True) if not step else None
    norm = nn.utils.clip_grad_norm_([*model.parameters(), *net.parameters()], 1., error_if_nonfinite=True,
                                    foreach=False)
    optimizer.step()
    first = {} if step else dict(before=before, after=shared_hash(model, False))
    return dict(step=step, values=values, signatures=signatures, gradients=lengths, norm=float(norm), seed=seed,
                clip=float((1./(norm+1.e-6)).clamp(max=1.)), memory=memory, shared=first)


def location(w: int, name: str, index: int) -> Path:
    return CACHE / f"s{w}-{name}-{index:03}.npz"


def snapshot(model, net, w: int, name: str, index: int, verify: bool) -> dict:
    arrays = {str(i)+"."+k: v for i, m in enumerate((model, net)) for k, v in storage.state(m).items()}
    return storage.retain(location(w, name, index), arrays, verify)


def restore(w: int, name: str, index: int, manifest: dict, device: str = DEVICE) -> tuple:
    receipt = OUT / f"s{w}-{name}.json"
    check(index in SNAPSHOTS and name in RECIPES and w in TRAIN and
          sha(receipt) == manifest["receipts"][str(w)][name], "Unknown or changed fitted model")
    data = storage.retrieve(location(w, name, index), read(receipt)["snapshots"][str(index)])
    model, net, cfg = build(w, name, device)
    for i, m in enumerate((model, net)):
        prefix = str(i) + "."
        m.load_state_dict({k[len(prefix):]: torch.from_numpy(v) for k, v in data.items() if k.startswith(prefix)})
        m.eval().requires_grad_(False)
    return model, net, cfg


def fit_one(w: int, name: str, data: dict, verify: bool, pilot: bool, *, probe: tuple | None = None) -> dict:
    check(probe is None or pilot, "Prebuilt modules are only allowed in the two-step wiring test")
    modules = build(w, name, DEVICE) if probe is None else probe
    model, net, _ = modules
    reg = old.regularizer().to(DEVICE).output_regularizer
    optimizer = optimize(model, net)
    history, states = [], {}
    if not pilot:
        states["0"] = snapshot(model, net, w, name, 0, verify)
    order = torch.arange(old.BATCH)[None].repeat(2, 1) if pilot else old.order(w)
    for i, ids in enumerate(order):
        x, u, prev, target = old.batch(data, ids, DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            h = old.visual.encode_detached(model.encoder, x, old.MICRO)
        seed = 93001 + 1024*w + i
        torch.manual_seed(seed)
        loss, forecasts, stats = heads(modules, reg, name, h, u, prev, target)
        if not i:
            check(torch.equal(h, forecasts["z"]) and torch.equal(h[:, :-1], forecasts["adjacent"])
                  and torch.equal(h[:, :1].expand(-1, 5, -1), forecasts["roll"]), "Non-neutral insert")
        loss.backward()
        entry = trace(i, modules, h, forecasts, stats, seed, x, optimizer)
        history.append(dict(index=digest(ids.numpy()), **entry))
        del x, u, prev, target, h, forecasts, stats, loss
        if not pilot and i+1 in SNAPSHOTS:
            states[str(i+1)] = snapshot(model, net, w, name, i+1, verify)
        if (i+1) % 16 == 0:
            print("Checked spatial updates", w, name, i+1, flush=True)
    return dict(seed=w, name=name, base=sum(v.numel() for v in model.parameters()),
                memory=sum(v.numel() for v in net.parameters()), trace=history, snapshots=states)


def completed(w: int, name: str, verify: bool, resume: bool) -> bool:
    marker = OUT / ("repeat" if verify else "original") / f"s{w}-{name}.json"
    receipt = OUT / f"s{w}-{name}.json"
    if resume and not marker.exists():
        return False
    entry = read(receipt)
    check(entry["seed"] == w and entry["name"] == name and len(entry["trace"]) == N // old.BATCH
          and set(entry["snapshots"]) == set(map(str, SNAPSHOTS)), "Incomplete RGB training")
    tag = dict(design=sha(OUT / "design.json"), receipt=sha(receipt), verify=verify)
    if resume:
        check(read(marker) == tag, "Unverified completion")
        for t in SNAPSHOTS:
            storage.retrieve(location(w, name, t), entry["snapshots"][str(t)])
    else:
        old.clips.save(marker, tag, False)
    return True


def run(args) -> None:
    gpu = old.bind()
    from sdpa_policy import sdpa_kernel_context

    check(not args.pilot or not args.resume, "Only formal runs support resume")
    if not args.pilot:
        spec = design(gpu)
        old.clips.save(OUT / "design.json", spec, args.verify)
        print("Locked spatial training", sha(OUT / "design.json"), flush=True)
    data = samples(gpu, args.pilot)
    book = {}
    with sdpa_kernel_context("math"):
        for w in (TRAIN[:1] if args.pilot else TRAIN):
            first = {}
            book[str(w)] = {}
            for name, recipe in RECIPES.items():
                path = OUT / f"s{w}-{name}.json"
                if args.resume and completed(w, name, args.verify, True):
                    result = read(path)
                    print("Rechecked trained model", w, name, flush=True)
                else:
                    torch.cuda.reset_peak_memory_stats()
                    before = time.monotonic()
                    result = fit_one(w, name, data, args.verify, args.pilot)
                    if not args.pilot:
                        old.clips.save(path, result, args.verify)
                        completed(w, name, args.verify, False)
                    print("Completed spatial model", w, name, len(result["trace"]),
                          torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(),
                          round(time.monotonic() - before, 2), flush=True)
                if not args.pilot:
                    book[str(w)][name] = sha(path)
                row = result["trace"][0]
                item = (row["signatures"], row["values"], row["shared"]["before"],
                        {k: v for k, v in row["gradients"].items() if k != "memory"})
                check(item == first.setdefault((recipe.spatial, recipe.anchor), item), "First gradient differs")
                gc.collect()
                torch.cuda.empty_cache()
    if not args.pilot:
        check(spec == design(gpu), "Changed design")
        inputs.seal(OUT / "training.json", dict(design=sha(OUT / "design.json"), receipts=book), args.verify)
    print("Verified spatial training", len(book), len(RECIPES), flush=True)


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(options())
