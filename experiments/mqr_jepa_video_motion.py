"""Before-update motion forecasts learned from real, previously completed video clips."""
from __future__ import annotations

from copy import deepcopy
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
from experiments import mqr_jepa_video_space as space
from mqr.jepa import spatial_motion as sm

archive, source, seal = space.archive, space.source, space.seal
video = space.previous.video
READOUTS = ("final", "color", "random", "projected")
SIMPLE = ("hold", "shrink", "commands")
MODES = (*sm.ARMS, "fixed", *sm.INTERVENTIONS)
DEVICE = "cuda:0"


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        p = source.CACHE / "motion" / f"trial{pilot}"
        return p, p / "arrays"
    return source.OUT / "motion", source.CACHE / "motion"


def inputs(pilot: int, gpu: str) -> tuple:
    """Check earlier source receipts before limiting the predictor to past indices."""
    trial = int(bool(pilot))
    spec, table, measured, mapping, cut = space.inputs(trial, gpu)
    loc, cache = space.paths(trial)
    receipt = signed(loc / "submitted.json")
    audit = signed(loc / "audit.json")
    check(read(loc / "design.json") == spec and receipt["design"] == sha(loc / "design.json")
          and audit["submitted"] == sha(loc / "submitted.json")
          and (pilot or audit["eligible"]), "Incomplete spatial evidence")
    data, base = source.paths(2 if pilot else 0)
    video_info = signed(data / "submitted.json")["videos"]["image"]
    codes = archive.retrieve(base / "image.npz", video_info["arrays"])
    estimates = archive.retrieve(cache / "estimates.npz", receipt["estimates"])
    _, inv, _, z = mapping
    visible = inv[:, :6].copy()
    past = dict(z=z[visible].copy(), actions=table["actions"][:, :5].copy(),
                **{s: estimates[s][visible].astype(np.float32) for s in READOUTS})
    check(np.array_equal(past["z"], codes["z"][:, :6])
          and np.array_equal(past["projected"], estimates["projected"][visible].astype(np.float32))
          and all(np.isfinite(x).all() for x in past.values()), "Different visible inputs")
    files = (Path(__file__), Path(sm.__file__), Path(sm.vm.__file__), Path(video.__file__),
             ROOT / "mqr/jepa/erasure_memory.py", ROOT / "analysis/mqr_jepa_video_motion_protocol.md",
             ROOT / "test_mqr_jepa_video_motion.py", ROOT / "analysis/mqr_jepa_video_motion.py")
    design = dict(pilot=pilot, gpu=gpu, parent=sha(loc / "audit.json"), methods=list(MODES+SIMPLE),
                  steps=[4, 2] if pilot else [320, 8], seeds=[0] if pilot else list(video.SEEDS),
                  visible={k: digest(a) for k, a in past.items()}, cut=cut,
                  files={str(f.relative_to(ROOT)): sha(f) for f in files})
    return design, table, past, codes["rollout"].copy(), inv.copy(), measured


def local_priors(model, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Use exactly one source frame per observed transition, including three-frame controls."""
    images = z[:, :-1].reshape(-1, 1, 192)
    commands = u.reshape(-1, 1, 10)
    prior = []
    for j in range(0, len(images), 128):
        action = model.action_encoder(commands[j:j+128])
        prior.append(model.predict(images[j:j+128], action)[:, -1])
    return torch.cat(prior).reshape(len(z), 5, 192)


def readout(arm: str) -> str:
    return arm if arm in READOUTS else "final"


@torch.no_grad()
def features(past: dict, actions: np.ndarray, predictions: np.ndarray, cut: int, model) -> tuple:
    """Only six frames, issued actions and candidate plans are in this data view."""
    check(set(past) == {"z", "actions", *READOUTS}, "Unexpected history channels")
    as_t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
    z, a = (as_t(past[k]) for k in ("z", "actions"))
    prior = local_priors(model, z, a)
    candidate = sm.Candidate(as_t(actions), as_t(predictions))
    x, raw = {}, dict(prior=prior.cpu().numpy())
    for k in READOUTS:
        history = sm.History(z, as_t(past[k]), a, prior)
        scale = sm.calibrate(sm.History(*(v[:cut] for v in history)),
                             sm.Candidate(*(v[:cut] for v in candidate)))
        x[k] = sm.prepare(history, candidate, scale)
        raw[k+"_center"] = scale.center.cpu().numpy()
        raw[k+"_factors"] = scale.factors.cpu().numpy()
    return x, raw


class Labels(NamedTuple):
    """Accessible only to the fitter after the corresponding submission."""
    index: np.ndarray
    target: np.ndarray

    def prefix(self, stop: int) -> torch.Tensor:
        if not 0 < stop <= len(self.index):
            raise ValueError("Invalid training boundary")
        a = self.target[self.index[:stop, 5:], :196]
        return torch.as_tensor(a, device=DEVICE, dtype=torch.float32)


def shortcuts(x: sm.Inputs, actions: np.ndarray, targets: torch.Tensor) -> dict:
    """Use only initial support supervision for all three simple predictions."""
    cut = len(targets)
    current = x.current.cpu().numpy().astype(float)
    y = targets.cpu().numpy().astype(float)
    delta = y[:, 1:] - y[:, :1]
    template = y[:, 1:].mean(0)
    base = template[None] - current[:cut, None]
    factor = ((base*delta).sum((0, 2)) / np.square(base).sum((0, 2)).clip(1.e-12)).clip(0., 1.)
    prior = (template[None] - current[cut:, None]) * factor[None, :, None]
    cumulative = actions.reshape(len(actions), 5, 5, 2).astype(float).sum(2).cumsum(1)
    command = []
    for j in range(5):
        q = cumulative[:, j]
        head = space.previous.vc.fit(q[:cut], delta[:, j], device=DEVICE)
        command.append(head(q[cut:]))
    return dict(hold=np.zeros_like(prior), shrink=prior, commands=np.stack(command, 1))


def schedule(ids: np.ndarray, cfg: dict, seed: int) -> list:
    a = video.schedule(ids, seed, cfg["pilot"])
    return [r[:cfg["steps"][int(i > 0)]].copy() for i, r in enumerate(a)]


def update(net, opt, x: sm.Inputs, target: torch.Tensor, indices: np.ndarray,
           initial: bool, scale: torch.Tensor) -> np.ndarray:
    """Train only on an accessible prefix, with fixed loss scale at all updates."""
    check(int(indices.max()) < len(target) == len(x.current) and int(indices.min()) >= 0, "Bad release")
    delta = target[:, 1:] - target[:, :1]
    net.train()
    records = []
    for j, ix in enumerate(torch.as_tensor(indices, device=DEVICE).unbind(0)):
        opt.param_groups[0]["lr"] = .0002 + (
            .0004*(1. + math.cos(math.pi*j/(len(indices)-1))) if initial else 0.)
        opt.zero_grad(set_to_none=True)
        error = net(x.subset(ix)) - delta[ix]
        cost = (error.square().mean(-1) / scale).mean()
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        records.append(torch.stack((cost.detach(), norm)))
    trace = torch.stack(records).cpu().numpy()
    check(np.isfinite(trace).all(), "Nonfinite training")
    return trace


@torch.no_grad()
def submit(net, fixed, x: sm.Inputs) -> dict:
    """Materialize every current prediction before any release of this cohort's labels."""
    net.eval()
    out = {net.arm: net(x).cpu().numpy()}
    if net.arm == "ring":
        out["fixed"] = fixed(x).cpu().numpy()
        out.update({k: net(x, k).cpu().numpy() for k in sm.INTERVENTIONS})
    check(all(np.isfinite(a).all() for a in out.values()), "Invalid predictions")
    return out


def one_arm(seed: int, arm: str, ids: np.ndarray, x: sm.Inputs, labels: Labels,
            cfg: dict, cache: Path, verify: bool) -> dict:
    cut = cfg["cut"]
    t = labels.prefix(cut)
    scale = (t[:, 1:]-t[:, :1]).square().mean((0, 2)).clamp_min(1.e-8)
    torch.manual_seed(63842+seed)
    net = sm.Predictor(arm, t[:, 1:].mean(0)).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, foreach=False)
    steps = schedule(ids, cfg, seed)
    training = {"0": update(net, opt, x.subset(slice(cut)), t, steps[0], True, scale)}
    fixed = deepcopy(net).eval().requires_grad_(False) if arm == "ring" else None
    groups = []
    for k, (start, stop) in enumerate(video.batches(ids, cfg["pilot"])):
        folder = cache / str(k)
        snapshot = archive.retain(folder / "before.npz", archive.state(net), verify)
        outputs = submit(net, fixed, x.subset(slice(start, stop)))
        sig = archive.retain(folder / "predictions.npz", outputs, verify)
        groups.append(dict(first=start, stop=stop, before=snapshot, predictions=sig))
        new = labels.prefix(stop)
        training[str(k+1)] = update(net, opt, x.subset(slice(stop)), new, steps[k+1], False, scale)
    return dict(arm=arm, seed=seed, schedule=[digest(v) for v in steps], batches=groups,
                parameters=sum(p.numel() for p in net.parameters()),
                final=archive.retain(cache / "final.npz", archive.state(net), verify),
                training=archive.retain(cache / "training.npz", training, verify))


def main() -> None:
    args, gpu = video.options(), source.visual.setup()
    cfg, table, past, rollout, inv, measured = inputs(args.pilot, gpu)
    root, cache = paths(args.pilot)
    seal(root / "design.json", cfg, False)
    future = table["actions"][:, 5:].copy()
    x, raw = features(past, future, rollout, cfg["cut"], source.model())
    labels = Labels(inv, measured["target"])
    simple = shortcuts(x["final"], future, labels.prefix(cfg["cut"]))
    base = archive.retain(cache / "inputs.npz", {**raw, **simple}, args.verify)
    keys = {}
    for seed in cfg["seeds"]:
        for arm in sm.ARMS:
            key = f"{seed}-{arm}"
            file = root / "models" / (key+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                row = one_arm(seed, arm, table["starts"][:, 0], x[readout(arm)], labels,
                              cfg, cache / key, args.verify)
                row["design"] = sha(root / "design.json")
                seal(file, row, args.verify)
            rec = signed(file) if args.verify else read(file)
            check(rec["design"] == sha(root / "design.json") and rec["arm"] == arm
                  and rec["seed"] == seed, "Stale predictors")
            keys[key] = sha(file)
            print("Submitted motion model", key, flush=True)
    check(inputs(args.pilot, gpu)[0] == cfg, "Source changed")
    seal(root / "submitted.json", dict(design=sha(root / "design.json"), models=keys, base=base), args.verify)


if __name__ == "__main__":
    main()
