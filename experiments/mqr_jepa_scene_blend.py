"""Precommit mixed codes, disagreement penalties and their elite means on signed CEM pools."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_ranking as pools

archive, seal = pools.archive, pools.seal
METHODS = ("original", "mixed", "penalty", "code_only", "pose_only", "mixed_pose", "penalty_pose", "ring")


def paths(args: Namespace) -> tuple[Path, Path]:
    if args.pilot:
        root = pools.base.CACHE/"scene_blend"/f"trial{args.pilot}"
        return root, root/"arrays"
    return pools.base.OUT/"scene_blend"/args.part, pools.base.CACHE/"scene_blend"/args.part


def source(args: Namespace) -> tuple:
    previous = Namespace(part=args.part, pilot=int(bool(args.pilot)), foreground=True)
    root, cache = pools.paths(previous)
    cfg = read(root/"design.json")
    # Bind the double-pass certificate without exposing any candidate outcomes to the scoring function.
    content = sha(root/"audit.json")
    check(read(root/"audit.verified.json") == dict(record=content) and args.foreground, "Need signed pool")
    sub = signed(root/"submitted.json")
    reference, _ = pools.control.reference(args.part)
    settings = read(reference/"design.json")
    check(sub["design"] == sha(root/"design.json") and cfg["parent"] == sha(reference/"audit.json")
          and cfg["selection"] == settings["selection"] and cfg["part"] == args.part
          and cfg["stage"] == 0 and cfg["foreground"] and cfg["gpu"] == pools.control.training.data.lewm.visual.setup()
          and all(sha(ROOT/k) == v for k, v in {**cfg["extra"], **cfg["source"]}.items()),
          "Changed reference scores")
    check(args.pilot or set(("pose_only", "code_only")).issubset(cfg["methods"]), "Missing controls")
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_scene_blend.py", ROOT/"test_mqr_jepa_scene_blend.py",
             ROOT/"analysis/mqr_jepa_scene_blend_protocol.md", ROOT/"analysis/mqr_jepa_scene_blend_first.py")
    spec = dict(part=args.part, pilot=args.pilot, gpu=cfg["gpu"], source=content, parent=sha(root/"submitted.json"),
                methods=list(METHODS), groups=cfg["groups"], selection=cfg["selection"], scale=settings["common"]["scales"],
                seed=settings["config"]["seed"], files={str(p.relative_to(ROOT)): sha(p) for p in files})
    return spec, root, cache, sub, cfg


def read_pool(root: Path, cache: Path, sub: dict, j: int) -> tuple:
    k = f"{j:03d}"
    p = root/"pools"/(k+".json")
    record = signed(p)
    check(record["design"] == sub["design"] and record["slot"] == j and sha(p) == sub["pools"][k],
          "Different candidate set")
    pool = archive.retrieve(cache/(k+"-last.npz"), record["arrays"])
    old = archive.retrieve(cache/(k+"-scored.npz"), sub["scores"][k])
    return pool, old


def decomposition(z: torch.Tensor, v: torch.Tensor, goal: torch.Tensor,
                  prior: dict[str, torch.Tensor]) -> torch.Tensor:
    """Preserve the upstream FP32 anchors. Use a common geometric multiplier within each candidate."""
    if (z.ndim != 2 or z.shape != v.shape or goal.shape != (1, z.shape[1]) or not len(z)
            or any(x.shape != (len(z),) or not x.isfinite().all() or (x < 0.).any() for x in prior.values())
            or not all(t.isfinite().all() for t in (z, v, goal))):
        raise ValueError("Invalid scores or target")
    a = prior["original"]
    identical = (z == v).all(-1)
    b = prior.get("code_only", torch.where(identical, a, .8*a+.2*(v-goal).square().sum(-1)))
    # A zero raw square distance can still have nonzero revised distance or vice versa.
    factor = torch.ones_like(a)
    positive = b > 0.
    factor[positive] = prior["ring"][positive]/b[positive]
    missing = ~positive & (a > 0.)
    if missing.any():
        if "pose_only" not in prior:
            raise ValueError("Unidentified multiplier")
        factor[missing] = prior["pose_only"][missing]/a[missing]
    pose = prior.get("pose_only", a*factor)
    check(((factor >= 1.-1.e-6) & (factor <= 26.**.125+1.e-6)).all()
          and torch.allclose(pose, a*factor, rtol=1.e-6, atol=1.e-6), "Different pose terms")
    delta = v-z
    mixed = (z+.2*delta-goal).square().sum(-1)
    cost = .16*delta.square().sum(-1)
    # Raw used a different reduction layout. Preserve exact ties when no correction exists.
    mixed = torch.where(identical, a, mixed)
    check(torch.allclose(mixed+cost, b, atol=5.e-6, rtol=1.e-5), "Disagreement identity failed")
    return torch.stack((a, mixed, a+cost, b, pose, mixed*factor, (a+cost)*factor, prior["ring"]))


def decide(pool: dict, scored: dict, methods: list, scale: torch.Tensor) -> dict:
    """Only the two submitted forecasts and score anchors enter the proposed stack."""
    device = scale.device
    prior = {k: torch.tensor(scored["scores"][i], device=device) for i, k in enumerate(methods)
             if k in METHODS}
    z = torch.as_tensor(pool["path"][:, -1], device=device)
    v = torch.as_tensor(scored["forecasts"][methods.index("ring")], device=device)
    goal = torch.as_tensor(pool["goal"], device=device)
    costs = decomposition(z, v, goal, prior)
    commands = torch.as_tensor(pool["commands"], device=device)
    rows = pools.ranks(costs, commands, scale)
    d = {k: tensor.cpu().numpy() for k, tensor in dict(scores=costs, **rows).items()}
    for k in prior:
        for key in ("elite", "means", "queues", "scores"):
            check(np.array_equal(d[key][METHODS.index(k)], scored[key][methods.index(k)]),
                  "Upstream "+key+" mismatch in "+k)
    return d


@torch.inference_mode()
def main() -> None:
    args = pools.control.options()
    cfg, root, cache, old, reference = source(args)
    out, store = paths(args)
    seal(out/"design.json", cfg, False)
    unit = torch.tensor(cfg["scale"], dtype=torch.float64, device="cuda:0")
    records = {}
    for j in range(len(cfg["selection"])):
        label = f"{j:03d}"
        pool, ranked = read_pool(root, cache, old, j)
        selected = decide(pool, ranked, reference["methods"], unit)
        records[label] = archive.retain(store/(label+"-means.npz"), selected, args.verify)
    seal(out/"submitted.json", dict(design=sha(out/"design.json"), decisions=records), args.verify)
    print("Submitted decomposition scores", len(records))


if __name__ == "__main__":
    main()
