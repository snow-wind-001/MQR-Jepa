"""Evaluate physical content after all normalization interventions have been submitted."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rgb_content as measure
from analysis import mqr_jepa_motion_training as independent
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_rgb_reprojection as study

run, old, sha = study.run, study.old, study.sha


@contextmanager
def buffers(model, values: dict, mode: str):
    """Reconstruct the protocol independently of the collector's condition map."""
    check(mode in {"base", "z", "p", "cross", "both"}, "Unknown BN condition")
    entries = []
    if mode in {"z", "cross", "both"}:
        entries.append((model.projector.net[1], "new_z"))
    if mode in {"p", "cross", "both"}:
        entries.append((model.pred_proj.net[1], "p_given_new" if mode == "both" else "p_given_old"))
    old_state = []
    try:
        for layer, field in entries:
            for part in ("running_mean", "running_var"):
                dest = getattr(layer, part)
                old_state.append((dest, dest.clone()))
                dest.copy_(values[field + "." + part])
        yield
    finally:
        for target, source in old_state:
            target.copy_(source)


def identity(actual: np.ndarray, expected: torch.Tensor) -> None:
    """Detect condition swaps even when a predictor leaves the images unchanged."""
    check(np.array_equal(actual, expected.cpu().numpy()), "Changed normalization intervention")


def replay(model, net, row: dict, commands: dict) -> dict:
    """Recompute Z and P on a fixed micro-batch using the upstream one-step API."""
    n = old.MICRO
    device = study.fit.DEVICE
    for k in old.PARTS:
        h = torch.from_numpy(row[k + "_h"][:n]).to(device)
        z = model.projector(h.reshape(-1, 192)).reshape_as(h)
        identity(row[k + "_z"][:n], z)
    start = z[:, 0].contiguous()
    checks = {}
    for arm in (*old.ARMS, *(old.MEMORY if "swap" in row else ())):
        plan = torch.from_numpy(commands.get(arm, commands["keep"])[:n]).to(device)
        method = arm if arm in old.MEMORY else "keep"
        last = torch.zeros_like(plan[:, :1])
        path = start[:, None]
        state = net.initial_state(n)
        for u in plan.unbind(1):
            result, last = model.rollout_one_step(path, u, last, 3)
            next_z, state = net.correct(path[:, -1], u, result[:, -1], state, method)
            path = torch.cat((path, next_z[:, None]), dim=1)
        identity(row[arm][:n], path[:, 1:])
        checks[arm] = independent.correction(model, start, plan, path[:, 1:],
                                              study.storage.state(net), net.kind, method)
    return checks


@torch.inference_mode()
def check_conditions(gpu: str, cal: dict, plan: dict, raw: dict, manifest: dict) -> dict:
    from sdpa_policy import sdpa_kernel_context

    book = old.trained(gpu)
    inputs = old.inputs.raw_part(raw, "evaluation")["command"]
    commands = old.commands(inputs, plan["normalization"])
    checks = {}
    with sdpa_kernel_context("math"):
        for w, name in run.selected(False):
            model, net, _ = study.fit.restore(w, name, run.N, book, study.fit.DEVICE)
            before = [study.storage.hashes(m) for m in (model, net)]
            values = run.moments(w, name, cal["models"][str(w)][name])
            group = checks.setdefault(str(w), {})[name] = {}
            for mode, sig in manifest["models"][str(w)][name].items():
                row = study.storage.retrieve(study.path(w, name, mode), sig)
                with buffers(model, values, mode):
                    group[mode] = replay(model, net, row, commands)
            check(before == [study.storage.hashes(m) for m in (model, net)], "Audit changed state")
            del row, model, net
            gc.collect()
            torch.cuda.empty_cache()
            print("Rebuilt projections", w, name, flush=True)
    return checks


def standardized(data: dict) -> dict:
    """Compute the probe's input scale without access to labels."""
    z = data["probe_z"].astype(float)
    center = z.mean((0, 1))
    scale = z.std((0, 1)).clip(1.e-10)

    def rms(x):
        return float(np.sqrt(np.square(x).mean()))

    def coordinates(x):
        return (x - center) / scale

    fields = ("evaluation_z", "keep", "mismatch", "neutral")
    return {k: dict(full=rms(coordinates(data[k])),
                    times=[rms(coordinates(x)) for x in data[k].swapaxes(0, 1)]) for k in fields}


def contrasts(values: dict) -> dict:
    result = {}
    for mode, grid in values.items():
        result[mode] = measure.compare(grid)
    for field in measure.KEYS:
        panel = result["shift_" + field] = {}
        for mode in study.MODES[1:]:
            for name in study.fit.RECIPES:
                diff = np.stack([values[mode][w][name][field] - values["base"][w][name][field]
                                 for w in TRAIN])
                check(diff.shape == (3, 372) and (field != "image" or mode != "p" or not diff.any()),
                      "Bad normalization comparison")
                panel[mode + "_" + name] = measure.metric.contrast(diff)
    return result


def check_grid(gpu: str, previous: dict) -> dict:
    manifest = old.verified(study.OUT / "receipts.json")
    check(manifest["design"] == sha(study.OUT / "design.json") and
          read(study.OUT / "design.json") == study.design(gpu) and
          set(manifest["models"]) == set(map(str, TRAIN)), "Changed evaluation")
    for w, models in manifest["models"].items():
        check(set(models) == set(study.fit.RECIPES), "Unpaired methods")
        for name, group in models.items():
            study.consistency(previous["models"][w][str(run.N)][name], group)
            for mode, sig in group.items():
                data = study.storage.retrieve(study.path(int(w), name, mode), sig)
                check(all(np.isfinite(v).all() for v in data.values()), "Nonfinite projections")
    return manifest


def audit(verify: bool) -> None:
    gpu = study.fit.bind()
    plan, raw = old.registered(gpu)
    calibration = run.approved(gpu)
    previous = old.verified(old.OUT / "receipts.json")
    manifest = check_grid(gpu, previous)
    baseline = old.verified(old.OUT / "scores.json")
    check(previous["design"] == study.PREVIOUS and baseline["receipt"] == sha(old.OUT / "receipts.json"),
          "Broken original submission or score link")
    checks = check_conditions(gpu, calibration, plan, raw, manifest)
    # No physical states are read until all methods, modes and submissions pass.
    probe, y = (measure.target(k, raw) for k in old.PARTS)
    check(previous["origins"] == plan["windows"][study.fit.N:]
          and baseline["labels"] == dict(probe=digest(probe), evaluation=digest(y)), "Changed labels")
    panels, ends = {}, {}
    for mode in study.MODES:
        models, grid = {}, {}
        for w in TRAIN:
            group, methods = {}, {}
            for name in study.fit.RECIPES:
                signatures = manifest["models"][str(w)][name][mode]
                data = study.storage.retrieve(study.path(w, name, mode), signatures)
                item, rows, group[name] = measure.evaluate(data, probe, y, name == study.fit.PRIMARY)
                item["rows"] = study.storage.retain(study.path(w, name, mode, True), rows, verify)
                if mode == "base":
                    check(item == baseline["panels"][str(run.N)]["models"][str(w)][name],
                          "Original image or prediction scores changed")
                item["standardized"] = standardized(data)
                methods[name] = item
            models[str(w)], grid[w] = methods, group
            print("Checked projected RGB", mode, w, flush=True)
        panels[mode], ends[mode] = models, grid
    results = contrasts(ends)
    check(results["base"] == baseline["panels"][str(run.N)]["comparisons"]
          and manifest == old.verified(study.OUT / "receipts.json") and calibration == run.approved(gpu)
          and read(study.OUT / "design.json") == study.design(gpu), "Changed paired comparisons")
    record = dict(receipt=sha(study.OUT / "receipts.json"), checks=checks, panels=panels, labels=baseline["labels"],
                  comparisons=results)
    old.seal(study.OUT / "scores.json", record, verify)
    print("Verified reprojected RGB", len(panels), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    audit(cli.parse_args().verify)
