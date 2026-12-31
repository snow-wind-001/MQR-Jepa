"""Evaluate six LeWM search priors on paired native PushT episodes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_lewm_pusht as base
from mqr.jepa import stream_spectrum as memory

BATCHES = 12
RESET = 4
SEEDS = tuple(750031 + j * 97 for j in range(BATCHES))
archive, seal = base.archive, base.seal


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.pilot < 0:
        p.error("Wiring trials have positive indices")
    return args


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        folder = base.CACHE / f"stream{pilot}"
        return folder, folder / "arrays"
    return base.OUT / "stream", base.CACHE / "stream"


def allocate(ep: np.ndarray, step: np.ndarray, lengths: np.ndarray,
             forbidden: np.ndarray, seeds: tuple, count: int) -> list:
    """Draw eligible frames, admitting just the first occurrence of each video."""
    if count < 1 or len(set(seeds)) != len(seeds) or len(ep) != len(step):
        raise ValueError("Invalid batch size, seeds or episode table")
    possible = step + 25 < lengths[ep]
    used = np.zeros(len(lengths), dtype=bool)
    used[forbidden] = True
    groups = []
    for seed in seeds:
        legal = np.flatnonzero(possible & ~used[ep])
        if len(legal) <= count:
            raise ValueError("Insufficient legal windows")
        order = np.random.default_rng(seed).permutation(len(legal)-1)
        selected = []
        for row in legal[order]:
            if not used[ep[row]]:
                selected.append(row)
                used[ep[row]] = True
                if len(selected) == count:
                    break
        if len(selected) < count:
            raise ValueError("Insufficient independent source episodes")
        idx = np.sort(selected)
        groups.append(np.stack((idx, ep[idx], step[idx]), 1).tolist())
    return groups


def inputs(pilot: int) -> tuple:
    args = argparse.Namespace(part="dev", pilot=0)
    upstream, cfg, dataset, scale, power, parent = base.inputs(args)
    source = base.OUT/"dev"
    check(signed(source/"audit.json")["submitted"] == sha(source/"submitted.json")
          and signed(source/"submitted.json")["design"] == sha(source/"design.json")
          and parent == read(source/"design.json"), "Original development protocol changed")
    train, held = base.restrictions()
    with h5py.File(base.DATA, "r", swmr=True) as f:
        ep, step, length = [f[n][:] for n in ("episode_idx", "step_idx", "ep_len")]
    original = base.selection(ep, step, length, held)
    forbidden = np.unique(np.concatenate([train, held] + [x[:, 1] for x in original.values()]))
    if pilot:
        groups = [original["pilot"].tolist()]*2
    else:
        groups = allocate(ep, step, length, forbidden, SEEDS, 50)
    files = (Path(__file__), Path(memory.__file__), ROOT/"analysis/mqr_jepa_push_stream.py",
             ROOT/"analysis/mqr_jepa_push_stream_protocol.md", ROOT/"test_mqr_jepa_push_stream.py",
             ROOT/"analysis/mqr_jepa_marker_panel.py")
    design = dict(pilot=pilot, selections=groups, seeds=list(SEEDS[:len(groups)]), reset=RESET,
                  source=sha(source/"audit.json"), parent=parent["common"], excluded=digest(forbidden),
                  arms=list(memory.ARMS), files={str(p.relative_to(ROOT)): sha(p) for p in files})
    return upstream, cfg, dataset, scale, power, design


def configuration(cfg, seed: int, n: int):
    """Only resample the paired origins and common seed, retaining the upstream solver."""
    from copy import deepcopy
    cfg = deepcopy(cfg)
    cfg.seed = seed
    cfg.eval.num_eval = n
    check(cfg.solver.seed == seed and cfg.world.num_envs == n and cfg.solver.batch_size == 1
          and cfg.solver.num_samples == 300 and cfg.solver.topk == 30 and cfg.solver.n_steps == 30,
          "Seed or population was not propagated")
    return cfg


def power_for(name: str, latest: dict, empirical: torch.Tensor) -> torch.Tensor:
    if name in memory.ADAPTIVE:
        x = latest[name].power
    elif name == "spectrum":
        return empirical
    elif name in ("smooth", "original"):
        x = memory.Memory.initial().power
    else:
        raise ValueError("Unknown control method")
    return torch.as_tensor(x, device=empirical.device, dtype=empirical.dtype)


def key(j: int, name: str) -> str:
    """All adaptive policies have the identical input and prior immediately after reset."""
    alias = "smooth" if j % RESET == 0 and name in memory.ADAPTIVE else name
    return f"b{j:02d}-{alias}"


def previous(path: Path, cache: Path, expected: dict, verify: bool) -> tuple:
    evidence = signed(path) if verify else read(path)
    check(evidence["request"] == expected, "Different task or previously submitted prior")
    return archive.retrieve(cache, evidence["arrays"]), evidence["arrays"]


@torch.inference_mode()
def main() -> None:
    args = options()
    upstream, template, dataset, scale, power, design = inputs(args.pilot)
    folder, cache = paths(args.pilot)
    seal(folder/"design.json", design, False)
    stamp = sha(folder/"design.json")
    model = upstream.swm.wm.utils.load_pretrained(template.policy).requires_grad_(False).eval().to("cuda:0")
    model.interpolate_pos_encoding = True
    records = {}
    for j, selection in enumerate(design["selections"]):
        if j % RESET == 0:
            latest = {n: memory.Memory.initial() for n in memory.ADAPTIVE}
        cfg = configuration(template, SEEDS[j], len(selection))
        pending = {}
        for name in memory.ARMS:
            tag = key(j, name)
            mode = "original" if name == "original" else "spectrum"
            prior = power_for(name, latest, power)
            request = dict(design=stamp, batch=j, tag=tag, mode=mode, power=prior.cpu().tolist())
            file, arrays = folder/"runs"/(tag+".json"), cache/(tag+".npz")
            done = file.with_suffix(".verified.json") if args.verify else file
            if tag in records or (args.resume and done.exists()):
                x, sig = previous(file, arrays, request, args.verify)
            else:
                model_prior = base.Recorder(model, mode, prior)
                x = base.collect(upstream, cfg, dataset, scale, dict(selection=selection), model_prior)
                sig = archive.retain(arrays, x, args.verify)
                seal(file, dict(request=request, arrays=sig), args.verify)
                print("Submitted PushT stream", tag, flush=True)
            records[tag] = sha(file)
            if name in memory.ADAPTIVE:
                pending[name] = latest[name].learn(name, x["sent"][:25], x["alive"][:25],
                                                    x["hit"][:25], np.asarray(design["parent"]["scales"]))
        latest = pending
    check(design == inputs(args.pilot)[-1], "Dependency changed during trials")
    seal(folder/"submitted.json", dict(design=stamp, records=records), args.verify)
    print("Submitted all paired streams", len(records), flush=True)


if __name__ == "__main__":
    main()
