"""Offline real UR5 forecasts and separately blinded goal plans for simulation-fitted adapters."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_predictor_forecasts as simulated
from experiments import mqr_jepa_real_signed as signed
from mqr.jepa import predictor_history as history

fit, e1 = simulated.fit, simulated.e1
real, prior = signed.real, signed.prior
CACHE = signed.HOME/"cache/pusht-predictor/real"
BASE = signed.BASE/"predictor"
OUT = BASE/"submitted.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_real_protocol.md"
Rule = history.HistoryPolicy
PRIMARY = "multi_ring"
ARMS = {
    **{m: (m, Rule()) for m in ("frozen", PRIMARY, "multi_last", "multi_sum", "multi_commuting",
                               "multi_linear", "multi_gru", "single_ring")},
    "no_history": (PRIMARY, Rule(writes=0)), "recent": (PRIMARY, Rule(writes=2)),
    "swap": (PRIMARY, Rule(swap=True)), "off": (PRIMARY, Rule(intervention="off")),
    "current": (PRIMARY, Rule(intervention="current")), "reset": (PRIMARY, Rule(intervention="reset")),
    "cold": ("frozen", Rule(writes=0, context=False)),
    "cold_ring": (PRIMARY, Rule(writes=0, context=False)),
}
NEGATIVES = ("wrong", "zero")
FORECASTS = (*ARMS, *(name+"_"+k for name in ("frozen", PRIMARY) for k in NEGATIVES))
PLANS = tuple(m for m in ARMS if m not in ("cold", "cold_ring"))
VIEWS = tuple(real.assets.VIEWS)
SPLITS = tuple(real.SPLITS)


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(history.__file__), Path(signed.__file__),
             ROOT/"test_mqr_jepa_predictor_real.py", signed.OUTPUT)
    return {**simulated.versions(), **signed.versions(),
            **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files}}


def design(gpu: str) -> dict:
    return dict(gpu=gpu, code=versions(), weights=list(TRAIN), source=signed.LOCK,
                arms={m: dict(net=n, history=asdict(policy)) for m, (n, policy) in ARMS.items()},
                views=list(VIEWS), plans=list(PLANS), forecasts=list(FORECASTS), primary=PRIMARY,
                scope="UR5 recordings with given operator commands or recorded goal, never executed")


def load(gpu: str, view: str, weight: int, reference: dict) -> dict:
    return {split: prior.load_checked(signed.HOME, real.DEFAULT_DIR, split, view, weight, gpu, d, signed.LOCK)
            for split, d in reference.items()}


def regimes(group: dict) -> dict:
    ids = group["starts"][:, 0]
    return {key: (ids >= lo) & (ids < hi) for key, (lo, hi) in signed.REGIMES.items()
            if np.any((ids >= lo) & (ids < hi))}


def negative_indices(starts: np.ndarray) -> np.ndarray:
    """Rotate commands between episodes inside each original scoring split."""
    indices = np.full(len(starts), -1)
    for lo, hi in ((0, 80), *signed.REGIMES.values()):
        selection = np.flatnonzero((lo <= starts[:, 0]) & (starts[:, 0] < hi))
        if len(selection):
            indices[selection] = selection[signed.negative(starts[selection])]
    check(np.array_equal(np.sort(indices), np.arange(len(indices)))
          and (starts[:, 0] != starts[indices, 0]).all(), "Invalid shuffled commands")
    return indices


def prefix(z: np.ndarray, u: np.ndarray) -> history.Prefix:
    check(z.shape == (len(u), 6, 192) and u.shape == (len(z), 5, 10), "Excess inputs")
    # Copy the allowed prefix only. No target or continuation shares its storage.
    return history.Prefix(*(torch.from_numpy(v.copy()).to(fit.DEVICE) for v in (z, u)))


def forecasts(model, nets: dict, data: history.Prefix, future: dict[str, torch.Tensor]) -> dict:
    """The forecast path never sees a goal. The only future information is commanded motion."""
    check(set(future) == {"actual", *NEGATIVES}, "Missing condition")
    result = {}
    for name, (key, rule) in ARMS.items():
        result[name] = history.forecast(model, nets[key], data, future["actual"], rule)
        if name in ("frozen", PRIMARY):
            for wrong in NEGATIVES:
                result[name+"_"+wrong] = history.forecast(model, nets[key], data, future[wrong], rule)
    check(torch.equal(result["frozen"], result["off"]), "Different memory-off forecasts")
    return result


def plans(model, nets: dict, data: history.Prefix, goal: torch.Tensor) -> dict:
    """No measured continuation actions, no outcomes, no hidden state."""
    commands = {}
    for name in PLANS:
        key, rule = ARMS[name]
        commands[name] = history.plan(model, nets[key], data, goal, rule).actions
    check(torch.equal(commands["frozen"], commands["off"]) and
          all(torch.equal(u[:, 0], commands["frozen"][:, 0]) for u in commands.values()),
          "Initial action changed, or memory disable failed")
    return commands


def propose(model, nets: dict, src: dict, old: dict, label: str) -> dict:
    outputs = {}
    # Submit the goal-conditioned actor first, by the original signed-plan groups.
    for group, mask in regimes(src).items():
        z = src["z"][mask, :6]
        u = src["actions"][mask, :5]
        goal = src["z"][mask, 10]
        entries = []
        for j in range(0, len(z), real.BATCH):
            s = slice(j, j+real.BATCH)
            result = plans(model, nets, prefix(z[s], u[s]), torch.from_numpy(goal[s].copy()).to(fit.DEVICE))
            entries.append({k: v.cpu().numpy() for k, v in result.items()})
        for m in PLANS:
            outputs[group+"__"+m] = np.concatenate([a[m] for a in entries])
        frozen = old["proposals"][group]
        check(digest(outputs[group+"__frozen"]) == frozen["nominal"]
              and digest(src["starts"][mask]) == frozen["ids"], "Archived Direct action drift "+label)

    u = src["actions"]
    future = dict(actual=u[:, 5:], wrong=u[negative_indices(src["starts"]), 5:],
                  zero=src["zero_raw"][:, 25:])
    mean, std = src["statistics"]
    future["zero"] = ((future["zero"]-mean)/std).reshape(-1, 5, 10).astype(np.float32)
    entries = []
    for j in range(0, len(u), real.BATCH):
        s = slice(j, j+real.BATCH)
        visible = prefix(src["z"][s, :6], u[s, :5])
        stimuli = {k: torch.from_numpy(v[s].copy()).to(fit.DEVICE) for k, v in future.items()}
        values = forecasts(model, nets, visible, stimuli)
        if j == 0:
            later = stimuli["actual"].clone()
            later[:, 3:] = -later[:, 3:]
            before = history.forecast(model, nets[PRIMARY], visible, later, ARMS[PRIMARY][1])
            check(torch.equal(before[:, :3], values[PRIMARY][:, :3]), "Future operator input leakage")
        entries.append({k: v.cpu().numpy() for k, v in values.items()})
    for m in FORECASTS:
        outputs[m] = np.concatenate([a[m] for a in entries])
    check(all(np.isfinite(v).all() for v in outputs.values()) and
          all(np.array_equal(outputs[m], src[k]) for m, k in
              (("frozen", "context"), ("cold", "cold"), ("frozen_zero", "zero"))),
          "Cannot reproduce original real forecasts")
    return outputs


@torch.inference_mode()
def run(verify: bool, pilot: bool) -> None:
    gpu = e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    receipts, _, _ = simulated.training()
    old = read(signed.OUTPUT)
    check(old["gpu"] == gpu and old["code"] == signed.versions(), "Changed UR5 data")
    spec = design(gpu)
    if not pilot:
        signed.frames.save(BASE/"design.json", spec, verify)
    reference = signed.reference_data()
    records = {}
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            model = fit.checkpoint(weight, receipts["weights"][str(weight)])
            nets = simulated.networks(weight)
            before = [fit.hashes(m) for m in (model, *nets.values())]
            for view in VIEWS:
                label = f"{view}-s{weight}"
                series = load(gpu, view, weight, reference)
                records[label] = {}
                for split in SPLITS:
                    submitted = propose(model, nets, series[split], old["cells"][label], label)
                    check(before == [fit.hashes(m) for m in (model, *nets.values())],
                          "Unexpected update during frozen real predictions")
                    if not pilot:
                        path = real.DEFAULT_DIR/f"{split}-{label}.json"
                        items = fit.retain(CACHE/f"{split}-{label}.npz", submitted, verify)
                        records[label][split] = dict(arrays=items, source=e1.sha256_file(path))
                    print("Checked UR5 submissions", label, split, len(submitted), flush=True)
                    if pilot and split == "validation":
                        return
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == design(gpu) and len(records) == 6, "Changed forecast configuration")
    signed.frames.save(OUT, dict(design=e1.sha256_file(BASE/"design.json"), panels=records), verify)
    print("Verified UR5 submissions", len(records), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = arg.parse_args()
    run(args.verify, args.pilot)
