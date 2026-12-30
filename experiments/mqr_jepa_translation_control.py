"""Replan using the shared shift at the actor only, with the original five JEPA calls."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_actor_control as base
from experiments import mqr_jepa_arrival_translation as trial
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import arrival_control as control, arrival_translation as shift
from mqr.jepa.arrival_memory import Path as Imagined

CACHE = enc.HOME/"cache/pusht-translation-control"
OUTPUT = frames.OUT/"translation_plans.json"
ARMS = ("frozen", *shift.MODES, "transverse_ring", "transverse_no_history")


def versions() -> dict:
    paths = (Path(__file__), Path(base.__file__), Path(control.__file__),
             ROOT/"analysis/mqr_jepa_translation_control.py", ROOT/"analysis/mqr_jepa_actor_control.py",
             trial.OUTPUT, trial.PROTOCOL)
    return {str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in paths}


class Translate:
    """One instance per plan. Its first read fixes the same vector for all later calls."""

    def __init__(self, arm: str, weights: dict, device: torch.device):
        self.mode, self.transverse = trial.METHODS[arm]
        self.weights = (torch.tensor(weights[arm]["coefficients"], device=device, dtype=torch.float64),)*4
        self.b = None
        self.index = 0

    def current(self, prefix: Imagined, first: Imagined) -> torch.Tensor:
        self.index += 1
        check(prefix.issued.shape[1] == self.index <= 4, "Changed prefix order")
        if self.index == 1:
            x = shift.basis(prefix, first, self.mode, transverse=self.transverse)
            self.b = shift.offset(x, self.weights[0])
        return prefix.endpoint+self.b


@torch.inference_mode()
def decide(model, first: Imagined, z: torch.Tensor, goal: torch.Tensor, previous: torch.Tensor,
           weights: dict) -> tuple[dict, dict]:
    values, ledger = [], None
    for name in ARMS:
        head = (control.Readout.fitted("frozen", {}, z.device) if name == "frozen"
                else Translate(name, weights, z.device))
        calls, handles = base.budget(model)
        try:
            actions, raw, inputs = control.plan(model, z, goal, previous, head, first)
        finally:
            for hook in handles:
                hook.remove()
        check(tuple(map(len, calls.values())) == (0, 5, 5, 10)
              and (ledger is None or ledger == calls), "Different calls or shapes")
        ledger = calls
        b = torch.zeros_like(z) if name == "frozen" else head.b
        check(torch.equal(inputs[:, 0], z) and torch.equal(inputs[:, 1:], raw[:, :-1]+b[:, None]),
              "Unexpected readout")
        values.append((actions, raw, inputs, b))
    return {k: torch.stack([row[i] for row in values]).cpu().numpy()
            for i, k in enumerate(("commands", "raw", "inputs", "offsets"))}, ledger


def cell(model, data: dict, meta: dict, weights: dict) -> tuple[dict, dict]:
    slots = data["slots"][100:]
    check(np.array_equal(slots, np.unique(slots)) and len(slots) > 0
          and min(slots) >= 0 and max(slots) < 100, "Misrouted slots")
    first = Imagined(*(torch.as_tensor(data[k][slots], device="cuda:0")
                       for k in ("start", "path", "commands")))
    current = [torch.as_tensor(data[k][100:], device="cuda:0") for k in ("start", "goal", "previous")]
    arrays, ledger = decide(model, first, *current, weights)
    cmd, raw = arrays["commands"], arrays["raw"]
    check(np.array_equal(cmd[0], data["commands"][100:]) and np.array_equal(raw[0], data["path"][100:])
          and (cmd[:, :, 0] == cmd[0, :, 0]).all() and (raw[:, :, 0] == raw[0, :, 0]).all(),
          "Changed Direct plan or first block")
    arrays.update(physical=inverse_transform(cmd, np.array(meta["scaler"])), slots=slots)
    check(all(np.isfinite(x).all() for x in arrays.values()), "Invalid rollout")
    return arrays, ledger


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        values = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in values.items()} == hashes, "Changed translation archive")
    return values


def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    inp, hashes = trial.prior.inputs()
    fit = read(trial.OUTPUT)
    check(fit["code"] == trial.version() and fit["gpu"] == gpu and fit["fork"]
          and hashes == read(trial.prior.OUTPUT)["inputs"], "Unverified support or failed screen")
    sources = versions()
    CACHE.mkdir(parents=True, exist_ok=True)
    panels = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", w)
            sha = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to("cuda:0")
            for key, meta in sorted(inp.items()):
                if w != meta["weight"] or meta["panel"] not in trial.motion.PANELS:
                    continue
                check(meta["checkpoint"] == sha, "Different weights")
                arrays, ledger = cell(model, enc.load(key, meta), meta, fit["heads"][str(w)])
                digests = {k: digest(v) for k, v in arrays.items()}
                path = CACHE/(key+".npz")
                if verify or path.exists():
                    load(key, digests)
                else:
                    with path.open("xb") as handle:
                        np.savez_compressed(handle, **arrays)
                panels[key] = dict(arrays=digests, calls=ledger, weight=w, draw=meta["draw"],
                                   panel=meta["panel"], replanned=len(arrays["slots"]))
                print("Translation plans", key, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(panels) == 36 and versions() == sources, "Incomplete or changed rollout")
    frames.save(OUTPUT, dict(scope="old_known_trajectories", gpu=gpu, code=sources,
                             arms=list(ARMS), panels=panels), verify)
    print("Checked plans", len(panels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
