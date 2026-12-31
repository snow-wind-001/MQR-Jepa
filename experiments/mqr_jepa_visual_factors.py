"""Submit matched Reacher controls across all viewer fits and planner redraws."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_live as live
from experiments import mqr_jepa_visual_keys as fit

base, archive, seal = live.prior, live.archive, live.seal
REFITS = ("ring", "gru", "endpoint", "recent", "constant", "add")
MASK = ("offline", "swap", "terminal", "clear")
NAMES = ("original", *REFITS, *MASK, "random")


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = base.native.CACHE/"visual_factors"/f"trial{pilot}"
        return root, root/"arrays"
    return base.native.OUT/"visual_factors", base.native.CACHE/"visual_factors"


def parent(pilot: int) -> tuple[Path, Path]:
    return live.paths(Namespace(pilot=int(bool(pilot)), panel="known" if pilot else "extra"))


def weights(pilot: int, seed: int) -> dict:
    models = {}
    for name in REFITS:
        cache, r = fit.original(pilot, seed, name)
        state = archive.retrieve(cache/f"{seed}-{name}.npz", r["fit"])
        state.pop("trace")
        net = base.vp.Observer(name)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
        models[name] = net.eval().requires_grad_(False)
        if name == "ring":
            torch.manual_seed(289013+seed)
            draw = base.vp.Observer()
            for k in ("center", "rms", "change_scale"):
                getattr(draw, k).copy_(getattr(net, k))
            check(archive.hashes(draw) == r["initial"], "Different prior")
            models["random"] = draw.eval().requires_grad_(False)
    return models


def spec(pilot: int) -> tuple[dict, dict]:
    gpu = base.training.data.visual.setup()
    root, _ = parent(pilot)
    details = read(root/"design.json")
    source = signed(root/"submitted.json")
    check(read(root/"audit.verified.json") == dict(record=sha(root/"audit.json")) and
          source["design"] == sha(root/"design.json") and details["common"]["gpu"] == gpu
          and details["groups"] == live.groups(pilot, "extra") and details["arms"] == ["original", "ring"]
          and all(sha(ROOT/k) == v for k, v in details["files"].items()), "Different control source")
    train, _ = base.training.paths(int(bool(pilot)))
    check(details["fit"] == sha(train/"audit.json") and
          read(train/"design.json") == base.training.design(int(bool(pilot)), gpu,
              base.training.Dataset(int(bool(pilot)), gpu)), "Unmatched weights")
    files = (Path(__file__), Path(fit.__file__), ROOT/"analysis/mqr_jepa_visual_factors.py",
             ROOT/"test_mqr_jepa_visual_factors.py", ROOT/"analysis/mqr_jepa_visual_control.py",
             ROOT/"analysis/mqr_jepa_visual_live_protocol.md")
    return dict(pilot=pilot, groups=details["groups"], scale=details["common"]["scale"], gpu=gpu,
                names=list(NAMES), seeds=[0] if pilot else [0, 1, 2], parent=sha(root/"audit.json"),
                source=sha(root/"submitted.json"), files={str(k.relative_to(ROOT)): sha(k) for k in files}), source


def original(pilot: int, k: str, sub: dict) -> dict:
    """Read only the prior action prefix and the new nominal plan and camera for surviving rows."""
    root, store = parent(pilot)
    label = k+"-original"
    file = root/"runs"/(label+".json")
    record = signed(file)
    check(sub["runs"][label] == sha(file) and record["label"] == label and record["design"] == sub["design"],
          "Unrecognized baseline")
    source = archive.retrieve(store/(label+".npz"), record["arrays"])
    return dict(slots=np.flatnonzero(source["alive"][25]), first=source["sent"][:25].copy(),
                paths=source["path_0"].copy(), measured=source["path_1"][:, 0].copy(),
                second=source["mean_1"].copy())


def commands(data: dict, bank: dict, scale: np.ndarray, device: str) -> dict:
    """Prepare all candidates before the independent counterfactual executions."""
    i = data["slots"]
    past = base.vp.History(*(torch.tensor(a, device=device) for a in
                           (data["paths"][i, 0], data["measured"], data["paths"][i, 1:],
                            data["first"].swapaxes(0, 1)[i])))
    features = base.vp.features(past)
    values = {"original": np.zeros((len(i), 2))}
    for kind in (*REFITS, "random"):
        values[kind] = bank[kind].estimate(features).residual.detach().cpu().double().numpy()
    for flag in MASK:
        q = bank["ring"].estimate(base.vp.features(past, flag), flag)
        values[flag] = q.residual.detach().cpu().double().numpy()
    states = np.stack([values[k] for k in NAMES])
    base_plan = base.queue(data["second"], scale)
    return dict(states=states, queues=np.stack([base.coast.cancel_impulse(base_plan, s) for s in states]))


@torch.inference_mode()
def main() -> None:
    args = base.live.study.options()
    root, store = paths(args.pilot)
    cfg, previous = spec(args.pilot)
    seal(root/"design.json", cfg, False)
    banks = {s: {k: m.cuda() for k, m in weights(args.pilot, s).items()} for s in cfg["seeds"]}
    stamps = {}
    for key in cfg["groups"]:
        observed = original(args.pilot, key, previous)
        outputs = [commands(observed, b, np.array(cfg["scale"]), "cuda:0") for b in banks.values()]
        arrays = {k: np.stack([v[k] for v in outputs]) for k in ("queues", "states")}
        stamps[key] = dict(observed={k: digest(v) for k, v in observed.items()},
                           arrays=archive.retain(store/(key+".npz"), arrays, args.verify))
        print("Submitted visual factor controls", key, flush=True)
    seal(root/"submitted.json", dict(design=sha(root/"design.json"), batches=stamps), args.verify)


if __name__ == "__main__":
    main()
