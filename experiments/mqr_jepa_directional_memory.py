"""Learn from measured visual responses and submit decisions without accessing evaluation outcomes."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_secant_responses as paired
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_predictor_fusion as training
from mqr.jepa import directional_memory as net

src, sim, sha = paired.source, paired.sim, paired.sha
SEEDS = (104729, 130363, 155921)
STEPS = (40, 100, 200)
LAMBDAS = (.01, .1, 1.)
LEARNED = (*net.KINDS, "ridge")
METHODS = (*LEARNED, "swap", "reset")
DEVICE = "cuda:0"


class Inputs(NamedTuple):
    x: torch.Tensor
    axis: torch.Tensor
    q: torch.Tensor


class Scale(NamedTuple):
    mean: torch.Tensor
    base: torch.Tensor
    odd: torch.Tensor
    even: torch.Tensor


class Estimate(NamedTuple):
    base: torch.Tensor
    odd: torch.Tensor
    even: torch.Tensor


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        path = src.CACHE/f"directions{args.pilot}"/args.task
        return path, path/"cache"
    root, cache = paired.visual.roots(args)
    return root/"directional", cache/"directional"


def upstream(args) -> tuple:
    opts = argparse.Namespace(task=args.task, pilot=int(bool(args.pilot)), nvidia=False)
    context, cfg, folder, book, _, _, visual, images = paired.records(opts)
    return context, cfg, folder, book, visual, images


def design(args, gpu: str) -> dict:
    cfg, source, _, book, _, _ = upstream(args)
    files = (Path(__file__), Path(net.__file__), Path(training.__file__), Path(paired.__file__),
             ROOT/"mqr/jepa/zero_fusion.py", ROOT/"analysis/mqr_jepa_directional_memory.py",
             ROOT/"analysis/mqr_jepa_directional_memory_protocol.md",
             ROOT/"test_mqr_jepa_directional_memory.py", ROOT/"test_mqr_jepa_directional_fit.py")
    return dict(task=args.task, pilot=args.pilot, gpu=gpu, torch=str(torch.__version__),
                origin=digest(np.asarray(cfg["origins"], np.int64)), shards=source["weights"],
                camera=cfg["visual"], audit=cfg["audit"], request_design=book["design"],
                code={str(k.relative_to(ROOT)):sha(k) for k in files}, models=list(METHODS),
                seeds=list(SEEDS), steps=list(STEPS), penalties=list(LAMBDAS),
                margin=net.MARGIN, time_weights=list(net.TIME_WEIGHTS), width=net.STATE)


def array(t: torch.Tensor) -> np.ndarray:
    return t.detach().contiguous().cpu().numpy().copy()


def cpu(v: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(v).double()


def describe(input_data: dict, stats: np.ndarray, action_hash: str) -> Inputs:
    """Check physical-unit history, use only nominal plans and assigned candidate axes."""
    history = input_data["history"].copy()
    check(history.dtype == np.float32 and stats.dtype == np.float64 and stats.shape == (2, history.shape[-1]),
          "Unexpected history units")
    history -= stats[0]
    history /= stats[1]
    check(digest(history.reshape(len(history), 1, -1)) == action_hash, "History standardization changed")
    u = torch.from_numpy(input_data["requests"][:, 0])
    x = net.features(cpu(input_data["start"]), cpu(input_data["goal"]), cpu(input_data["paths"][:, 0]),
                     u.double(), cpu(history))
    codes = (input_data["pattern"][:, None] == src.PATTERNS).all(2)
    check(np.all(codes.sum(1)==1) and np.array_equal(src.PATTERNS, net.SHAPES[1:]), "Wrong timing mode")
    q = net.patterns(x, torch.from_numpy(codes.argmax(1)+1))
    axis = cpu(input_data["axis"])
    for arm in range(5):
        actual = net.revise(u, q, axis, torch.full((len(x),), arm))
        check(np.array_equal(array(actual), input_data["requests"][:, arm]), "Unobserved plan proposed")
    return Inputs(x, axis, q)


def labels(data: dict) -> net.Labels:
    """Return signed and symmetric terms only from observed image features."""
    values = [cpu(data[name+"_"+k]) for k in ("z", "spatial") for name in ("start", "target", "observed")]
    return net.targets(*values, torch.from_numpy(data["present"]))


def part(ctx: tuple, split: str, pilot: int) -> tuple[Inputs, net.Labels | None]:
    """No diagnostic images or physical observations can reach an optimizer."""
    check(split in dict(src.PARTS), "Unknown partition")
    _, cfg, folder, book, visual, images = ctx
    descriptors, targets = [], []
    for key, _, _ in src.batches(bool(pilot)):
        if not pilot and not key.startswith(split+"-"):
            continue
        row = book["batches"][key]
        data = src.load(folder, key, row)
        descriptors.append(describe(data, np.asarray(cfg["scale"]), row["log"]["inputs"]["action"]))
        if split != "diagnostic":
            image = paired.unpack(visual/(key+".npz"), images["batches"][key])
            targets.append(labels(image))
    view = (slice(None) if not pilot or split == "diagnostic" else
            slice(0, 12) if split == "fit" else slice(12, 16))
    x = Inputs(*(torch.cat(v)[view] for v in zip(*descriptors, strict=True)))
    y = net.Labels(*(torch.cat(v)[view] for v in zip(*targets, strict=True))) if targets else None
    check(len(x.x) == (dict(src.PARTS)[split] if not pilot else dict(fit=12, validation=4, diagnostic=16)[split]),
          "Wrong response cohort")
    return x, y


def move(data: tuple, device: str = DEVICE) -> tuple:
    return type(data)(*(x.to(device=device, dtype=torch.bool if x.dtype == torch.bool else torch.float32)
                        for x in data))


def summarize(y: net.Labels) -> Scale:
    """Fit scales ignoring unavailable outcomes. Each t5 observation enters once."""
    mean = (y.base*y.single).sum(0)/y.single.sum(0).clamp_min(1)

    def rms(x, mask, floor):
        return ((x.square()*mask).sum()/mask.sum().clamp_min(1)).sqrt().clamp_min(floor)

    return Scale(mean, rms(y.base-mean, y.single, .2), rms(y.odd, y.pair, .015), rms(y.even, y.triple, .015))


def standard(y: net.Labels, s: Scale) -> Estimate:
    return Estimate((y.base-s.mean)/s.base, y.odd/s.odd, y.even/s.even)


def restore(v: Estimate, s: Scale) -> Estimate:
    return Estimate(v.base*s.base+s.mean, v.odd*s.odd, v.even*s.even)


def loss(pred: Estimate, y: net.Labels, s: Scale) -> torch.Tensor:
    terms = []
    for p, target, mask in zip(pred, standard(y, s), y[3:], strict=True):
        val = F.smooth_l1_loss(p, target, reduction="none", beta=.5)
        terms.append((val*mask).sum()/mask.sum().clamp_min(1))
    return torch.stack(terms)


def estimate(model: net.DirectionalMemory, x: Inputs, change: str = "keep") -> Estimate:
    value = model(x.x, x.q, change)
    return Estimate(value.base, value.project(x.axis), value.even)


def record(checkpoint: Path, model: dict, score: torch.Tensor, verify: bool) -> dict:
    terms = array(score)
    check(np.isfinite(terms).all(), "Nonfinite validation")
    return dict(weights=training.retain(checkpoint, model, verify),
                error=float(terms[1])+float(terms[2]), terms=terms.tolist())


def optimize(folder: Path, kind: str, seed: int, train: tuple, val: tuple, s: Scale, verify: bool,
             pilot: bool) -> dict:
    """Full-batch training on the physical GPU selected by the study binding."""
    data, y = train
    valid, targets = val
    check(data.x.device == torch.device(DEVICE), "GPU 0 required for optimization")
    torch.manual_seed(seed)
    model = net.DirectionalMemory(data.axis.size(1), kind).to(DEVICE)
    model.normalize_from(data.x)
    initial = training.hashes(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01, foreach=False)
    scores, trace = {}, []
    steps = (1, 2) if pilot else STEPS
    for t in range(1, steps[-1]+1):
        optimizer.zero_grad(set_to_none=True)
        terms = loss(estimate(model, data), y, s)
        total = .25*terms[0]+terms[1]+terms[2]
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., foreach=False)
        optimizer.step()
        trace.append(torch.cat((terms.detach(), grad.detach()[None])))
        if t in steps:
            with torch.inference_mode():
                model.eval()
                score = loss(estimate(model, valid), targets, s)
                scores[str(t)] = record(folder/f"{t}.npz", training.state(model), score, verify)
                model.train()
    trace = array(torch.stack(trace))
    check(np.isfinite(trace).all(), "Nonfinite training")
    return dict(initial=initial, count=sum(p.numel() for p in model.parameters()),
                candidates=scores, selected=min(scores, key=lambda k:scores[k]["error"]),
                trace=digest(trace), first=trace[0].tolist(), last=trace[-1].tolist())


def linear_features(inputs: Inputs, center: torch.Tensor, scale: torch.Tensor) -> Estimate:
    """Generate [N,T,(R),F] ridge designs. Both signed and cumulative summaries are causal."""
    y = ((inputs.x-center)/scale).clamp(-5., 5.)
    y = torch.cat((y, torch.ones_like(y[..., :1])), -1)
    q = inputs.q.transpose(1, 2)
    x = y[:, net.BLOCKS]
    total = net.prefix(q)[:, net.BLOCKS][..., None]/5.
    power = net.prefix(q.square())[:, net.BLOCKS][..., None]/5.
    signed = net.prefix(q[..., None]*y[:, :, None])[:, net.BLOCKS]/math.sqrt(5.)
    coeff = torch.cat((signed, x[:, :, None]*total), -1)
    odd = (inputs.axis[:, None, None, :, None]*coeff[..., None, :]).flatten(-2)
    even = torch.cat((x[:, :, None]*power, x[:, :, None]*total.square()), -1)
    return Estimate(x, odd, even)


def linear_estimate(x: Inputs, model: dict) -> Estimate:
    rows = linear_features(x, model["center"], model["scale"])
    return Estimate(*((v*model[k]).sum(-1) for k,v in zip(Estimate._fields, rows, strict=True)))


def linear_fit(folder: Path, train: tuple, val: tuple, s: Scale, verify: bool) -> dict:
    x, y = train
    check(x.x.device == torch.device(DEVICE), "GPU 0 required for ridge regression")
    data = Inputs(*(v.double() for v in x))
    f = data.x
    model = dict(center=f.mean((0, 1)), scale=f.std((0, 1), unbiased=False).clamp_min(.025))
    design = linear_features(data, **model)
    scores = {}
    for j, lam in enumerate(LAMBDAS):
        for key, a, b, mask in zip(Estimate._fields, design, standard(y, s), y[3:], strict=True):
            left, right = a[mask], b[mask].double()
            identity = torch.eye(a.size(-1), device=f.device, dtype=f.dtype)
            model[key] = torch.linalg.solve(left.T@left+lam*max(len(left), 1)*identity, left.T@right)
        valid = Inputs(*(v.double() for v in val[0]))
        out = loss(linear_estimate(valid, model), val[1], s)
        scores[str(j)] = record(folder/f"{j}.npz", {k:array(v) for k,v in model.items()}, out, verify)
    return dict(candidates=scores, count=sum(model[k].numel() for k in Estimate._fields),
                selected=min(scores, key=lambda k:scores[k]["error"]))


def fit(cache: Path, ctx: tuple, args) -> dict:
    parts, report = [], {}
    for key in ("fit", "validation"):
        x, y = part(ctx, key, args.pilot)
        report[key] = dict(descriptors=[digest(array(t)) for t in x], targets=[digest(array(t)) for t in y],
                           counts=[array(mask.sum(0)).tolist() for mask in y[3:]])
        parts.append((move(x), move(y)))
    train, val = parts
    s = summarize(train[1])
    models = {}
    for kind in LEARNED:
        if kind == "ridge":
            models[kind] = {"linear":linear_fit(cache/kind, train, val, s, args.verify)}
        else:
            models[kind] = {str(seed):optimize(cache/kind/str(seed), kind, seed, train, val, s,
                                               args.verify, bool(args.pilot)) for seed in SEEDS}
        print("Checked local response fit", args.task, kind, flush=True)
    return dict(data=report, scale=[array(t).tolist() for t in s], models=models)


def weights(cache: Path, kind: str, seed: str, row: dict) -> dict:
    chosen = row["selected"]
    path = (cache/kind if kind=="ridge" else cache/kind/seed)/(chosen+".npz")
    score = row["candidates"][chosen]
    return {k:cpu(v) for k,v in training.retrieve(path, score["weights"]).items()}


@torch.no_grad()
def predict(cache: Path, report: dict, x: Inputs, method: str) -> Estimate:
    """All diagnostic submissions use CPU double precision and no measured labels."""
    s = Scale(*(torch.tensor(t, dtype=torch.double) for t in report["scale"]))
    kind = method if method in LEARNED else "ring"
    outputs = []
    for seed, item in sorted(report["models"][kind].items()):
        tensors = weights(cache, kind, seed, item)
        if kind == "ridge":
            pred = linear_estimate(x, tensors)
        else:
            model = net.DirectionalMemory(x.axis.size(1), kind).double().eval()
            model.load_state_dict(tensors)
            pred = estimate(model, x, "keep" if method == kind else method)
        outputs.append(restore(pred, s))
    return Estimate(*(torch.stack(t) for t in zip(*outputs, strict=True)))


def submit(cache: Path, report: dict, x: Inputs, verify: bool) -> dict:
    results = {}
    for method in METHODS:
        output = predict(cache, report, x, method)
        decision = net.rank(output.odd, output.even)
        values = {k:array(v) for item in (output, decision) for k, v in item._asdict().items()}
        results[method] = sim.store(cache/(method+".npz"), values, verify)
    return dict(descriptors=[digest(array(t)) for t in x], methods=results)


def baselines(ctx: tuple, pilot: int) -> dict:
    """Commit Direct and additional-forward Z ordering before reading outcomes."""
    _, _, folder, book, _, _ = ctx
    result = []
    for key, _, _ in src.batches(bool(pilot)):
        if pilot or key.startswith("diagnostic-"):
            raw = src.load(folder, key, book["batches"][key])
            initial = cpu(raw["start"])[:, None, None]
            target = cpu(raw["goal"])[:, None, None]
            predicted = cpu(raw["paths"])[:, :, net.BLOCKS]
            value = net.progress(initial, target, predicted, .01)
            result.extend((value*value.new_tensor(net.TIME_WEIGHTS)).sum(2).argmax(1).tolist())
    return dict(direct=[0]*len(result), jepa=result)


def run(args) -> None:
    gpu = training.bind()
    folder, cache = roots(args)
    spec = design(args, gpu)
    sim.save(folder/"design.json", spec, args.verify)
    ctx = upstream(args)
    report = fit(cache, ctx, args)
    sim.write(folder/"fit.json", dict(design=sha(folder/"design.json"), **report), args.verify)
    x, absent = part(ctx, "diagnostic", args.pilot)
    check(absent is None, "Target access at selection")
    book = submit(cache, report, x, args.verify)
    book["baselines"] = baselines(ctx, args.pilot)
    check(spec == design(args, gpu), "Changed experiment or inputs")
    sim.write(folder/"choices.json", dict(fit=sha(folder/"fit.json"), **book), args.verify)
    print("Verified local response submissions", args.task, len(x.x), flush=True)


def options(doc: str, all_tasks: bool = False):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--task", required=True, choices=(*TASKS, "all") if all_tasks else tuple(TASKS))
    p.set_defaults(nvidia=False)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(args.pilot >= 0 and not (args.task=="all" and args.pilot), "Unknown pilot")
    return args


if __name__ == "__main__":
    run(options(__doc__))
