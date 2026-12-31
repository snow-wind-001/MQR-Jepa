"""Re-run command-conditioned Direct policies on the original 1,200 development starts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_command_forecasts as study
from experiments import mqr_jepa_motion_control as old
from experiments import mqr_jepa_staged_clear as restriction

fit, sha, train = study.fit, study.sha, study.train
ARMS = (*study.METHODS, "ring", "remove", "tail", "swap")
PANELS = old.PANELS


def paths(pilot: int) -> tuple[Path, Path]:
    return tuple(p/"control" for p in train.paths(pilot))


def design(gpu: str, pilot: int, table: dict, windows: list) -> dict:
    original = old.design(gpu, table, windows)
    check(read(old.OUT/"design.json") == original, "Different public models or control sources")
    files = (Path(__file__), Path(restriction.__file__), ROOT/"analysis/mqr_jepa_command_control.py",
             ROOT/"analysis/mqr_jepa_command_control_protocol.md", ROOT/"test_mqr_jepa_command_control.py",
             old.OUT/"receipts.json", old.OUT/"design.json")
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in files}, pilot=pilot,
                upstream=original, methods=list(ARMS), primary="ring", main=list(study.METHODS),
                forecast=study.design(gpu, pilot), seed=612037, support=train.B if pilot else 4096)


def validate(name: str, traces: dict, entries: dict) -> None:
    base = traces["frozen"]
    item = traces[name]
    a, b = (entries[k]["receipt"]["calls"] for k in ("frozen", name))
    check(name in ARMS and a[0]["inputs"] == b[0]["inputs"] and
          np.array_equal(item["first"][:, 0], base["first"][:, 0]) and
          np.array_equal(item["prefix"][:7], base["prefix"][:7]), "Changed before the sixth command")
    if (len(a) == len(b) == 2 and np.array_equal(item["slots"], base["slots"]) and
            a[1]["inputs"] == b[1]["inputs"]):
        check(np.array_equal(item["second"][:, 0], base["second"][:, 0]),
              "Changed first block on identical replanning inputs")


def previous(history: dict, key: str, cell: dict, name: str, pilot: int) -> None:
    before = history["cells"][key]
    check(before["origins"] == cell["origins"] and before["scale"] == cell["scale"],
          "Changed starting conditions")
    if name == "frozen" or (name == "empty" and not pilot):
        label = "frozen" if name == "frozen" else "plain_ring"
        check(cell["arms"][name] == before["arms"][label], "Previous trajectory did not reproduce")


def variant(name: str):
    return study.history.Variant(study.reader(name), intervention=study.policy(name), projector=False)


def run_cell(archive, key: str, meta: dict, model, nets: dict, scaler, processor, pool,
             args, cache: Path, history: dict) -> dict:
    origin = old.physical.baseline(key, meta)
    starts = origin["starts"]
    source = old.camera.inputs(restriction.selected(archive, starts), starts)
    stats = np.stack((scaler.mean_, scaler.scale_))
    check(digest(source[-1]) == origin["trace"]["initial_history_sha256"] and
          digest(stats) == origin["trace"]["action_statistics_sha256"], "Different action data")
    traces = {}
    cell = dict(origins=starts, arms={}, scale=stats.tolist())
    for name in ARMS:
        net = nets[study.reader(name)]
        spec = variant(name)

        def solve(images, goals, previous_u):
            scaled = scaler.transform(previous_u.copy().reshape(-1, 2)).reshape(len(previous_u), 10)
            prior = torch.as_tensor(scaled, device=fit.DEVICE)
            view = study.bound(net, name, prior)
            receipt, actions = old.solve(model, view, spec, processor, scaler, images, goals, previous_u)
            check(old.e1.array_digest(torch.from_numpy(scaled[:, None])) == receipt["inputs"]["action"],
                  "Different past for actor and predictor")
            return receipt, actions

        info, trajectory = old.physical.fork(solve, source, meta["draw"], stats, pool)
        if name == "frozen":
            old.physical.check_baseline(origin, info, trajectory)
        stored = fit.retain(cache/key/(name+".npz"), trajectory, args.verify)
        traces[name] = trajectory
        cell["arms"][name] = dict(receipt=info, arrays=stored)
        validate(name, traces, cell["arms"])
        previous(history, key, cell, name, args.pilot)
        print("Submitted live primed control", key, name, flush=True)
    return cell


@torch.inference_mode()
def execute(args, auditor=None) -> tuple:
    """Common addressing only. The auditor performs a separate physical and model reconstruction."""
    gpu = old.e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    root, cache = paths(args.pilot)
    book = study.approved(gpu, args.pilot)
    table = old.frames.groups()
    inventory, _, windows = study.history.training()
    spec = design(gpu, args.pilot, table, windows["windows"])
    keys = old.keys(table, bool(args.pilot))
    history = read(old.OUT/"receipts.json")
    check(history["design"] == sha(old.OUT/"design.json") and set(keys).issubset(history["cells"]),
          "Missing original executions")
    old.clips.save(root/"design.json", spec, args.verify or auditor is not None)
    if auditor:
        submitted = train.rgb.verified(root/"receipts.json")
        check(set(submitted["cells"]) == set(keys) and submitted["design"] == sha(root/"design.json"),
              "Unverified control submissions")
    _, processor = study.history.tokens.preprocess()
    scalers = old.cached.scaling(None, table)
    results = {}
    with h5py.File(old.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for w in TRAIN[:1] if args.pilot else TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            nets = study.networks(w, args.pilot, book)
            before = [fit.hashes(n) for n in (model, *nets.values())]
            for key in keys:
                meta = table[key]
                if meta["weight"] != w:
                    continue
                check(old.physical.baseline(key, meta)["checkpoint"]["sha256"] == panel["weights"],
                      "Incorrect checkpoint")
                shared = (archive, key, meta, model, nets, scalers[meta["panel"]],
                          processor, pool, args, cache, history)
                if auditor:
                    results[key] = auditor(*shared, submitted["cells"][key])
                else:
                    results[key] = run_cell(*shared)
                del shared
                check(before == [fit.hashes(n) for n in (model, *nets.values())], "Unexpected parameter update")
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(set(results) == set(keys) and spec == design(gpu, args.pilot, old.frames.groups(), windows["windows"])
          and book == study.approved(gpu, args.pilot), "Unaligned or changed control inputs")
    if auditor:
        check(submitted == train.rgb.verified(root/"receipts.json"), "Changed actions during verification")
    else:
        train.rgb.seal(root/"receipts.json", dict(design=sha(root/"design.json"), cells=results), args.verify)
    return results, table


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(1 <= args.workers <= 12 and args.pilot >= 0, "Wrong worker or pilot selection")
    return args


if __name__ == "__main__":
    rows, _ = execute(options())
    print("Verified primed command controls", len(rows), len(ARMS), flush=True)
