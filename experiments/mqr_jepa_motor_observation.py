"""Blind actuator changes on preassigned E1 PushT starts. No learner sees the hidden channel."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import math
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_development_scale as scales
from experiments import mqr_jepa_staged_clear as restricted
from experiments import mqr_jepa_staged_control as old

base, fit, clips, physical, sha = old.base, old.fit, old.clips, old.physical, old.sha
OUT, CACHE = clips.OUT / "motor", clips.CACHE / "motor"
REFERENCE = "9757cd1d768f7c286e8e0e30bdb0a2072d2b871ac90c41ba9b96a0ea47dbc0b8"
ANGLE = math.radians(15)
C, S = .85 * math.cos(ANGLE), .85 * math.sin(ANGLE)
CHANNELS = {"A": [0., [[1., 0.], [0., 1.]]],
            "B": [.35, [[C, S], [-S, C]]],
            "C": [.82, [[C, S], [-S, C]]],
            "D": [.60, [[1.12, -.18], [.08, .72]]]}


def actuator(command: np.ndarray, channel: str) -> np.ndarray:
    """External causal transport of [B,T,2] requests, zero internal state only at reset."""
    check(channel in CHANNELS and command.ndim == 3 and command.shape[2] == 2
          and command.dtype == np.float32 and np.isfinite(command).all(), "Bad requested trajectory")
    if channel == "A":
        return command.copy()
    lag, matrix = CHANNELS[channel]
    result = np.empty_like(command)
    velocity = np.zeros((len(command), 2), dtype=np.float64)
    drive = command.astype(np.float64) @ np.array(matrix)
    for j in range(command.shape[1]):
        velocity = lag * velocity + (1. - lag) * drive[:, j]
        result[:, j] = velocity
    return result


def suffix(first: np.ndarray, slots: np.ndarray, requested: np.ndarray, channel: str) -> np.ndarray:
    """Preserve the filter state across the real replanning boundary."""
    check(first.shape[1:] == requested.shape[1:] == (25, 2) and len(slots) == len(requested)
          and np.issubdtype(slots.dtype, np.integer)
          and np.array_equal(slots, np.unique(slots)) and np.all((0 <= slots) & (slots < len(first))),
          "Lost motor history")
    return actuator(np.concatenate((first[slots], requested), axis=1), channel)[:, 25:]


def root(pilot: int) -> tuple:
    cache = CACHE / (f"pilot{pilot}" if pilot else "native")
    return (cache if pilot else OUT), cache


def design(table: dict, gpu: str) -> dict:
    spec = base.design(table, gpu)
    files = [Path(__file__), Path(restricted.__file__), Path(old.__file__),
             ROOT / "analysis/mqr_jepa_motor_observation_protocol.md",
             ROOT / "analysis/mqr_jepa_motor_observation.py",
             ROOT / "test_mqr_jepa_motor_observation.py", old.OUT / "receipts.json"]
    check(sha(files[-1]) == REFERENCE, "Changed first plans")
    spec.update(primary="observations", arms=["direct", "late"], channels=CHANNELS,
                code={**spec["code"], **scales.provenance(),
                      **{str(f.relative_to(ROOT)): sha(f) for f in files}})
    spec.pop("methods", None)
    return spec


def grid(table: dict, pilot: int) -> list:
    keys = [k for w in TRAIN for k, v in sorted(table.items())
            if v["weight"] == w and v["panel"] in physical.PANELS]
    check(len(keys) == 36 and len(set(keys)) == 36, "Wrong development sample")
    return keys[:1] if pilot else keys


def historical(key: str) -> dict:
    receipt = read(old.OUT / "receipts.json")
    path = old.OUT / "cells" / (key + ".json")
    check(sha(path) == receipt["cells"][key] and receipt["design"] == sha(old.OUT / "design.json"),
          "Missing historical input")
    return read(path)


def visible(initial: dict, history: np.ndarray, request: np.ndarray, live: dict,
            nominal: np.ndarray, late: np.ndarray) -> dict:
    """Separate image-derived observations from physics, applied actions and termination labels."""
    slots = live["slots"]
    end = live["cls_late"][:, 0] if len(slots) else initial["cls_late"][:0, 0]
    start = initial["cls_late"][:, 0]
    valid = (start[slots, 7] > 0) & (end[:, 7] > 0)
    delta = np.where(valid[:, None], end[:, :2] - start[slots, :2], 0.)
    check(np.isfinite(delta).all(), "Invalid visual observation")
    return dict(first=request, prior=history[:, -1], slots=slots, delta=delta, valid=valid,
                direct=nominal, late=late)


def cell(key: str, meta: dict, runtime: tuple, archive, pool, cache: Path, verify: bool) -> dict:
    model, processor, net, scale = runtime
    original = physical.baseline(key, meta)
    previous = historical(key)
    check(original["starts"] == previous["origins"], "Incorrect starts")
    view = restricted.selected(archive, original["starts"])
    rgb, goal, private, history = physical.camera.inputs(view, original["starts"])
    stats, limit = base.checked_input(original, scale, history)
    initial, call = base.scene.observe(model, processor, scale, rgb, goal, history, net.readers, old.STAGES)
    first = inverse_transform(initial["commands"], stats)
    before = fit.retain(cache / "initial.npz", initial, verify)
    check(before == previous["initial"] and call == previous["call"]
          and digest(first) == digest(inverse_transform(initial["commands"], np.array(previous["scale"]))),
          "Initial Direct did not reproduce")
    row = dict(scale=stats.tolist(), limit=limit, starts=original["starts"], first=before, call=call, channels={})
    for name in CHANNELS:
        folder = cache / name
        applied = actuator(first, name)
        stage, slots, points = base.active(private, meta["draw"], applied, pool)
        live, calls = dict(slots=slots, prefix=points), [call]
        nominal = late = np.empty_like(first[:0])
        if len(slots):
            arrived = np.stack([stage[i][3] for i in slots])
            past = first[slots, -5:].copy()
            after, record = base.scene.observe(model, processor, scale, arrived, goal[slots],
                                               past, net.readers, old.STAGES)
            live.update(after)
            calls.append(record)
            nominal = inverse_transform(after["commands"], stats)
            late = base.commands(net, after, past, nominal, "late", limit, fit.DEVICE)
        entry = dict(calls=calls, live=fit.retain(folder / "live.npz", live, verify),
                     public=fit.retain(folder / "observed.npz",
                                       visible(initial, history, first, live, nominal, late), verify),
                     arms={})
        for arm, requested in (("direct", nominal), ("late", late)):
            response = suffix(first, slots, requested, name)
            trajectory = base.observer.continue_from(private, meta["draw"], applied, response,
                                                     stage, slots, pool)
            entry["arms"][arm] = fit.retain(folder / (arm + ".npz"), trajectory, verify)
        if name == "A":
            old_a = previous["prefixes"]["frozen"]
            check(calls == old_a["calls"] and entry["live"] == old_a["after"]
                  and entry["arms"]["direct"] == previous["arms"]["frozen"]
                  and entry["arms"]["late"] == previous["arms"]["frozen_late"], "Changed nominal execution")
        row["channels"][name] = entry
    return row


@torch.inference_mode()
def execute(args, audit=None) -> None:
    """Each call starts an independent reader and simulator; audit does not call cell()."""
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = old.e1.bind_gpu()
    cv2.setNumThreads(1)
    root_dir, cache = root(args.pilot)
    table = base.observer.frames.groups()
    spec = design(table, gpu)
    keys = grid(table, args.pilot)
    design_file, receipt = root_dir / "design.json", root_dir / "receipts.json"
    clips.save(design_file, spec, args.verify or audit is not None)
    result = dict(design=sha(design_file), cells={})
    if audit is not None:
        if not args.pilot:
            check(read(receipt.with_suffix(".verified.json")) == {"record": sha(receipt)}, "Pending repeat")
        record = read(receipt)
        check(record["design"] == result["design"] and set(record["cells"]) == set(keys), "Lost observation")
        result.update(receipt=sha(receipt))
    scales_by_panel = scales.scaling(None, table)
    inventory, _, _ = old.previous.forecast.training()
    _, processor = fit.tokens.preprocess()
    with h5py.File(clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for w in (TRAIN[:1] if args.pilot else TRAIN):
            model = fit.checkpoint(w, inventory["weights"][str(w)])
            net = base.networks(w, gpu)
            before = base.fingerprints(model, net)
            for key in keys:
                meta = table[key]
                if meta["weight"] != w:
                    continue
                runtime = model, processor, net, scales_by_panel[meta["panel"]]
                file = root_dir / "cells" / (key + ".json")
                if audit is None:
                    case = cell(key, meta, runtime, archive, pool, cache / key, args.verify)
                    clips.save(file, case, args.verify)
                    result["cells"][key] = sha(file)
                else:
                    check(sha(file) == record["cells"][key], "Inconsistent streams")
                    result["cells"][key] = audit(key, meta, runtime, archive, pool, cache / key, read(file))
                print("Checked motor observations", key, flush=True)
            check(before == base.fingerprints(model, net), "Changed source weights")
            del runtime, model, net
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == design(base.observer.frames.groups(), gpu), "Stale inputs")
    path = receipt if audit is None else root_dir / "checks.json"
    clips.save(path, result, args.verify)
    if args.verify:
        clips.save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)
    print("Verified motor observations", len(result["cells"]), len(CHANNELS))


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilot", type=int, default=0)
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    args = parser.parse_args()
    check(args.pilot >= 0, "Negative pilot")
    return args


if __name__ == "__main__":
    execute(options())
