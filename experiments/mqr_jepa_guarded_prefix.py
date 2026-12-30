"""Collect disjoint paired, unmodified Guarded A trajectories for second-solve interventions."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import gc
from itertools import product
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, dev_starts, digest, read
from experiments import mqr_jepa_block_control as blocks
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_guarded as guarded
from experiments import mqr_jepa_intact_panel as panel

HOME = e1.DEFAULT_HOME
OUTPUT = blocks.OUTPUT.parent/"pusht-guarded-prefix"
DRAWS = (35101, 35203, 35309, 35411, 35521, 35623)
PROTOCOL = ROOT/"analysis/mqr_jepa_guarded_prefix_protocol.md"


def fresh(home: Path) -> tuple[dict, dict]:
    """Sample by source episode, sharing one new scaler across the six groups."""
    import h5py
    import hdf5plugin  # noqa: F401

    prior, reserved = e1.partitions(home, "pusht", "pusht_expert_train", 100)
    earlier = blocks.partitions(home, prior)
    ref = read(earlier[blocks.DRAWS[0]])
    train = ref["splits"]["train"]
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        allowed = np.intersect1d(train, np.flatnonzero(f["ep_len"][:].ravel() > 25))
    sample = np.random.default_rng(51283).choice(allowed, (len(DRAWS), 100), replace=False)
    eligible = np.setdiff1d(train, sample.ravel())
    paths = {}
    for draw, group in zip(DRAWS, sample, strict=True):
        path = home/"cache"/f"guarded-prefix-pusht-{draw}.json"
        val = np.setdiff1d(np.arange(ref["num_episodes"]), np.union1d(eligible, group))
        spec = dict(ref, seed=51283, splits=dict(train=eligible.tolist(), val=val.tolist(),
                                                test=sorted(group.tolist())))
        if path.exists():
            check(read(path) == spec, "Different prefix manifest")
        else:
            panel.create(path, spec)
        paths[draw] = path
    return paths, reserved


class Capture(guarded.Collector):
    """Observe the real winning t=0 trajectory and permitted solver inputs, without modification."""

    def select(self, slot: int, entries: list) -> dict:
        if self.first is None:
            for j, field in enumerate(("actions", "costs", "paths")):
                self.arrays[f"prefix_{slot}_{field}"] = torch.cat([row[j] for row in entries]).cpu().numpy()
        return super().select(slot, entries)

    def solve(self, solver, solve, live: list[int], info: dict, *args, **kwargs) -> dict:
        initial = args[0] if args else kwargs.get("init_action")
        check(initial is None or initial.numel() == 0, "Unexpected partial plan")
        if self.first is not None:
            self.arrays["generator"] = solver.torch_gen.get_state().cpu().numpy().copy()
            for k in ("pixels", "goal", "action"):
                value = info[k]
                check(torch.is_tensor(value) and len(value) == len(live), "Unexpected replay input")
                self.arrays["input_"+k] = value.detach().cpu().numpy().copy()
        return super().solve(solver, solve, live, info, *args, **kwargs)


def versions() -> dict:
    return dict(protocol=e1.sha256_file(PROTOCOL), script=e1.sha256_file(Path(__file__)),
                reference=guarded.source_hashes(), packages=panel.sources(), runtime=panel.environment())


def cell(folder: Path, seed: int, draw: int, mode: str) -> Path:
    return folder/(guarded.key("pusht", seed, draw, mode)+".json")


def check_path(folder: Path, seed: int, draw: int, mode: str, sources: dict) -> dict:
    path = cell(folder, seed, draw, mode)
    row = read(path)
    ticket = read(folder/"requests"/path.name)
    check(ticket["code"] == sources and ticket["manifest"] == row["manifest_sha256"]
          and ticket["issued_ns"] < row["rollout_started_ns"] < row["rollout_finished_ns"]
          and (row["train_seed"], row["eval_seed"], row["mode"]) == (seed, draw, mode),
          "Changed prefix collector or ticket")
    if mode == "baseline":
        check(e1.sha256_file(HOME/row["cache"]) == row["cache_sha256"], "Different saved prefix arrays")
    return row


def run(smoke: Path | None) -> None:
    folder = smoke or OUTPUT
    if smoke:
        check(HOME/"cache" in folder.resolve().parents and not folder.exists(), "Use a new cache folder")
    sources = versions()
    gpu = e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401

    check(Path(evaluator.__file__).resolve() == e1.REFERENCE/"eval.py", "Unexpected evaluator")
    if smoke:
        path, reserved = e1.partitions(HOME, "pusht", "pusht_expert_train", 12)
        splits, weights, n = {32171: path}, (3072,), 12
    else:
        splits, reserved = fresh(HOME)
        weights, n = TRAIN, 100
    with h5py.File(HOME/"datasets/pusht_expert_train.h5", "r") as file:
        lengths = file["ep_len"][:].ravel()
    for weight, draw, mode in product(weights, splits, ("plain", "baseline")):
        manifest = splits[draw]
        dest = cell(folder, weight, draw, mode)
        print("PREFIX", weight, draw, mode, flush=True)
        if dest.is_file():
            check_path(folder, weight, draw, mode, sources)
            continue
        ticket = folder/"requests"/dest.name
        if not ticket.is_file():
            panel.create(ticket, dict(code=sources, manifest=e1.sha256_file(manifest), issued_ns=time.time_ns()))
        check(read(ticket)["code"] == sources and read(ticket)["manifest"] == e1.sha256_file(manifest),
              "Different specification on restart")
        trace = HOME/"cache/upstream"/folder.name/(dest.stem+".txt.json")
        cache = HOME/"cache/guarded"/folder.name/(dest.stem+".npz")
        check(not trace.exists() and not cache.exists(), "Earlier completed attempt needs inspection")
        logfile = HOME/"log"/(folder.name+"-"+dest.stem+f"-{time.time_ns()}.txt")

        def save(target, row):
            check(target == dest and row["starts"] == dev_starts(read(manifest)["splits"]["test"],
                  lengths, n, draw), "Different prefix starts")
            if mode == "baseline":
                ref = read(cell(folder, weight, draw, "plain"))
                check(row["trace"] == ref["trace"] and row["paired_reset"] == ref["paired_reset"]
                      and row["episode_successes"] == ref["episode_successes"], "Recording affected a control")
                row["cache_sha256"] = e1.sha256_file(HOME/row["cache"])
            row["upstream_sha256"] = e1.sha256_file(trace)
            panel.create(target, row)

        with patch.object(e1, "partitions", return_value=(manifest, reserved)), \
                patch.object(e1, "write_json", save), patch.object(guarded, "Collector", Capture), \
                logfile.open("x") as log, redirect_stdout(log):
            guarded.evaluate(evaluator, HOME, folder, "pusht", weight, draw, mode, n, gpu)
        check(versions() == sources, "Source changed during collection")
        check_path(folder, weight, draw, mode, sources)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path)
    run(parser.parse_args().smoke)
