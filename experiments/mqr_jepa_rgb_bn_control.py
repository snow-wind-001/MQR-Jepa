"""Evaluate fixed deployment statistics in native PushT without changing any fitted weights."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from typing import Callable, Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_rgb_calibration as cal
from experiments import mqr_jepa_rgb_control as old

fit, old_read, storage = cal.fit, cal.old, cal.storage
sha, physical, motion = cal.sha, old.physical, old.motion
NAMES = (old.BASE, old.PRIMARY)
GRID = {mode + "_" + key: (mode, key) for mode in cal.bn.MODES
        for key in (old.SPECS if mode == "both" else NAMES)}
SPECS = {k: old.SPECS[key] for k, (_, key) in GRID.items()}
OUT, CACHE = cal.OUT / "control", cal.CACHE / "control"
REFERENCE = "654ce06ed5268fa0024911998a2898254eb85eb2f5051752e99d02c147e93f91"
CALIBRATION = "1c7c0d55ee071fe58a1d4ca88abaec3c7011ae21a01665d77cebfb7d76d5d8ef"


def folders(pilot: bool) -> tuple[Path, Path]:
    return (CACHE / "pilot", CACHE / "pilot") if pilot else (CACHE / "native", OUT)


def design(gpu: str, table: dict, plan: dict) -> dict:
    controls = old.OUT / "design.json"
    population = cal.OUT / "design.json"
    files = (Path(__file__), Path(cal.__file__), ROOT / "analysis/mqr_jepa_rgb_bn_control.py",
             ROOT / "analysis/mqr_jepa_rgb_bn_control_protocol.md", ROOT / "test_mqr_jepa_rgb_bn_control.py",
             ROOT / "analysis/mqr_jepa_rgb_reprojection.py", ROOT / "experiments/mqr_jepa_rgb_reprojection.py",
             controls, population, cal.OUT / "checks.json", cal.OUT / "receipts.json",
             old.OUT / "receipts.json", old.OUT / "outcomes.json")
    reference = old.design(gpu, table, plan)
    check(sha(controls) == REFERENCE and read(controls) == reference and sha(population) == CALIBRATION
          and read(population) == cal.design(gpu), "Changed RGB evaluation")
    return dict(gpu=gpu, grid={k: list(v) for k, v in GRID.items()}, primary="both_" + old.PRIMARY,
                reference=REFERENCE, calibration=CALIBRATION, code={str(p.relative_to(ROOT)): sha(p) for p in files})


def previous() -> dict:
    receipt = old_read.verified(old.OUT / "receipts.json")
    scores = old_read.verified(old.OUT / "outcomes.json")
    check(receipt["design"] == REFERENCE and scores["receipt"] == sha(old.OUT / "receipts.json"),
          "Missing original controls")
    return receipt["cells"]


def subset(d: dict, mode: str) -> dict:
    return {key: d[name] for name, (cond, key) in GRID.items() if cond == mode}


def same_inputs(arms: dict) -> None:
    check(set(arms) == set(GRID), "Unpaired normalization grid")
    old.same_inputs(subset(arms, "both"))
    first = arms["both_" + old.BASE]["receipt"]["calls"][0]
    for entry in arms.values():
        initial = entry["receipt"]["calls"][0]
        check(all(initial[k] == first[k] for k in ("inputs", "preceding", "rgb", "goal", "calls")),
              "Changed image, command or budget")


def models(w: int, book: dict, moments: dict, install: Callable) -> Iterator[tuple]:
    """Both orientations use independent installers and the same frozen network."""
    for key in fit.RECIPES:
        model, net, _ = fit.restore(w, key, cal.N, book, fit.DEVICE)
        before = [storage.hashes(m) for m in (model, net)]
        stats = cal.moments(w, key, moments["models"][str(w)][key])
        for name, (mode, _) in GRID.items():
            if SPECS[name].trained != key:
                continue
            with install(model, stats, mode):
                yield name, model, net
            check(before == [storage.hashes(m) for m in (model, net)], "Changed deployed parameters")
        del model, net, stats
        gc.collect()
        torch.cuda.empty_cache()


def execute(args, cache: Path, table: dict, stats, specs: dict, networks: Callable,
            label: str) -> dict:
    """Freshly simulate all cells. Each call sees its own RGB goal and its own actual past."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    scale = motion.cached.restore(stats, digest(stats))
    _, processor = storage.tokens.preprocess()
    cells = {}
    with h5py.File(fit.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for w, keys in old.groups(table, args.pilot).items():
            inputs = {}
            for key in keys:
                truth = physical.baseline(key, table[key])
                starts = truth["starts"]
                x = physical.camera.inputs(old.restricted.selected(archive, starts), starts)
                check(digest(x[-1]) == truth["trace"]["initial_history_sha256"], "Wrong command history")
                inputs[key] = x
                cells[key] = dict(weight=w, origins=starts, arms={})
            for name, model, net in networks(w):
                def solve(x, g, prior):
                    return motion.solve(model, net, specs[name], processor, scale, x, g, prior)
                for key in keys:
                    receipt, arr = physical.fork(solve, inputs[key], table[key]["draw"], stats, pool)
                    arrays = storage.retain(cache / key / (name + ".npz"), arr, args.verify)
                    check(name not in cells[key]["arms"], "Duplicate policy")
                    cells[key]["arms"][name] = dict(receipt=receipt, arrays=arrays)
                    print("Submitted", label, key, name, flush=True)
                del model, net
            del inputs
    check(all(set(v["arms"]) == set(specs) for v in cells.values()), "Missing network")
    return cells


@torch.inference_mode()
def collect(args) -> None:
    gpu = fit.bind()
    table = motion.frames.groups()
    plan, _ = old_read.registered(gpu)
    manifest, book = cal.approved(gpu), old_read.trained(gpu)
    spec = design(gpu, table, plan)
    history = previous()
    cache, out = folders(args.pilot)
    fit.clips.save(out / "design.json", spec, args.verify)
    print("Locked calibrated control", sha(out / "design.json"), flush=True)
    stats = old.scale_stats(plan["normalization"])
    cells = execute(args, cache, table, stats, SPECS,
                    lambda w: models(w, book, manifest, cal.bn.setting), "calibrated control")
    for k, cell in cells.items():
        same_inputs(cell["arms"])
        check(cell["origins"] == history[k]["origins"] and all(
            v["arrays"] == history[k]["arms"][name]["arrays"] for name, v in subset(cell["arms"], "base").items()),
            "Original physical commands or states changed")
    check(spec == design(gpu, motion.frames.groups(), plan) and cal.approved(gpu) == manifest
          and old_read.trained(gpu) == book and previous() == history, "Changed control sources")
    save = fit.clips.save if args.pilot else old_read.seal
    save(out / "receipts.json", dict(design=sha(out / "design.json"), cells=cells), args.verify)
    print("Verified calibrated control", len(cells), len(GRID), flush=True)


if __name__ == "__main__":
    collect(motion.launch(__doc__))
