"""Ten additional, source-disjoint batches with the unmodified LeWM inertia observer."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_coast_sources as prior
from experiments import mqr_jepa_lewm_reacher as native

seal, archive = native.seal, native.archive
SERIES = 770963
N_BATCH = 10


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    check(a.pilot >= 0, "Positive trial required")
    return a


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = native.CACHE / "repeat" / f"trial{pilot}"
        return root, root / "arrays"
    return native.OUT / "repeat", native.CACHE / "repeat"


def permitted() -> np.ndarray:
    """Only inspect previous episode allocations, never their controls or outcomes."""
    lengths = np.full(10000, 201, dtype=np.int64)
    pool = prior.previous.pool("reacher", lengths)
    sectors = [prior.previous.allocate(pool, lengths, "reacher", b) for b in (False, True)]
    old, _ = prior.approved(lengths)
    episodes, t = np.divmod(np.arange(lengths.sum()), 201)
    camera = native.partition(episodes, t, lengths)
    forbidden = np.r_[np.concatenate(sectors)[:, 0], np.concatenate(list(old.values()))[:, 0],
                      np.concatenate(list(camera.values()))[:, 1]]
    allowed = np.setdiff1d(pool[:, 0], forbidden)
    check(len(pool) == 8734 and len(allowed) == 557, "Unexpected source inventory")
    return allowed


def allocation(pool: np.ndarray, pilot: int) -> list[dict]:
    """Each row is [archive index, recording, zero-based initial step]."""
    if (pool.ndim != 1 or pool.dtype.kind not in "iu" or len(pool) != 557
            or not np.array_equal(np.unique(pool), pool) or pool[0] < 0 or pool[-1] >= 10000):
        raise ValueError("Expected 557 distinct, sorted, eligible source ids")
    rng = np.random.default_rng(SERIES)
    videos = rng.permutation(pool)
    starts = rng.integers(0, 176, len(videos))
    rows = np.c_[201*videos + starts, videos, starts]
    result = []
    for j in range(1 if pilot else N_BATCH):
        x = rows[500:503] if pilot else rows[50*j:50*(j+1)]
        result.append(dict(seed=772111 if pilot else SERIES+1+101*j,
                           selection=x[np.argsort(x[:, 0])].tolist()))
    return result


def setup(pilot: int) -> tuple:
    upstream, cfg, dataset, scale, source = native.inputs(SimpleNamespace(part="dev", pilot=0))
    root = native.OUT / "dev"
    check(read(root / "design.json") == source
          and signed(root / "audit.json")["submitted"] == sha(root / "submitted.json"),
          "Original controller not verified")
    pool = permitted()
    paths = (Path(__file__), Path(prior.__file__), Path(prior.previous.__file__),
             ROOT / "analysis/mqr_jepa_reacher_repeat.py",
             ROOT / "analysis/mqr_jepa_reacher_repeat_protocol.md",
             ROOT / "test_mqr_jepa_reacher_repeat.py")
    design = dict(pilot=pilot, source=sha(root / "audit.json"), eligible=digest(pool),
                  batches=allocation(pool, pilot), common=source["common"],
                  files={str(f.relative_to(ROOT)):sha(f) for f in paths})
    return upstream, cfg, dataset, scale, design


def local(cfg, group: dict) -> tuple:
    from omegaconf import OmegaConf
    from copy import deepcopy
    current = deepcopy(cfg)
    current.seed = group["seed"]
    current.eval.num_eval = len(group["selection"])
    check(current.world.num_envs == current.eval.num_eval and current.solver.seed == current.seed,
          "Batch seed or width did not propagate")
    return current, dict(config=OmegaConf.to_container(current, resolve=True), selection=group["selection"])


def ready(folder: Path, verify: bool) -> bool:
    name = "submitted.verified.json" if verify else "submitted.json"
    return (folder / name).exists()


@torch.inference_mode()
def main() -> None:
    args = options()
    root, cache = paths(args.pilot)
    upstream, template, dataset, scale, cfg = setup(args.pilot)
    seal(root / "design.json", cfg, False)
    parent = sha(root / "design.json")
    net = upstream.swm.wm.utils.load_pretrained(template.policy).eval().requires_grad_(False).cuda()
    net.interpolate_pos_encoding = True
    power = torch.ones(25, dtype=torch.float64, device="cuda:0")
    cells = []
    for j, group in enumerate(cfg["batches"]):
        config, spec = local(template, group)
        folder, path = root / str(j), cache / str(j)
        submitted = folder / "submitted.json"
        if not (args.resume and ready(folder, args.verify)):
            controller = native.base.Recorder(net, "original", power)
            with native.native.renderer() as gl:
                raw = native.base.collect(upstream, config, dataset, scale, spec, controller)
            slots, x = native.accessible(raw, scale)
            estimates = native.correction(x, "cuda:0")
            data = archive.retain(path / "world.npz", raw, args.verify)
            control = archive.retain(path / "control.npz", dict(slots=slots, **estimates), args.verify)
            seal(folder / "plans.json", dict(design=parent, group=j, config=spec["config"],
                 world=data, gl=gl, inputs={k:digest(v) for k,v in x.items()}, control=control), args.verify)
            trace = native.execute(raw, slots, estimates["queues"], spec)
            execution = archive.retain(path / "execution.npz", trace, args.verify)
            seal(submitted, dict(design=parent, group=j, plans=sha(folder / "plans.json"),
                                 execution=execution), args.verify)
        record = signed(submitted) if args.verify else read(submitted)
        check(record["design"] == parent and record["group"] == j
              and record["plans"] == sha(folder / "plans.json"), "Incorrect previous generation")
        cells.append(sha(submitted))
        print("Submitted Reacher extension", j, flush=True)
    check(setup(args.pilot)[-1] == cfg, "Changed signed inputs")
    seal(root / "submitted.json", dict(design=parent, cells=cells), args.verify)


if __name__ == "__main__":
    main()
