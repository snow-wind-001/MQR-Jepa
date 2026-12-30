"""Recompute the second Direct solve using the selected commands in its own predictions."""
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
from analysis import mqr_jepa_temporal_planes as past
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_actor_control as actor
from mqr.jepa import predictive_control as control

prior = past.plans
frames, enc, e1 = prior.frames, prior.enc, prior.e1
CACHE = enc.HOME/"cache/pusht-predictive"
OUTPUT = frames.OUT/"predictive_plans.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_predictive_control_protocol.md"
ARMS = control.ARMS


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(control.__file__), Path(actor.__file__),
             ROOT/"test_mqr_jepa_predictive_control.py", prior.OUTPUT, past.OUTPUT, Path(past.__file__))
    return {**prior.versions(), **{str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}}


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in arrays.items()} == hashes, "Changed predictive control plans")
    return arrays


def previous(key: str, meta: dict, u: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Round exactly like upstream, including its original inputs to the second solve."""
    scale = np.array(meta["scaler"])
    h = u[ids, -5:].copy()
    h -= scale[0]
    h /= scale[1]
    h = h.reshape(len(ids), 10)
    with np.load(enc.CACHE/(key+".npz"), allow_pickle=False) as f:
        recorded = f["previous"]
    check(digest(recorded) == meta["sha256"]["previous"] and np.array_equal(recorded[100:], h),
          "Different replan history")
    return h


@torch.inference_mode()
def cell(model, key: str, meta: dict, old: dict, first: np.ndarray | None) -> tuple:
    data = prior.history.source(key, meta)
    ids, u = prior.history.old.before(key, data, meta)
    h = previous(key, meta, u, ids)
    device = "cuda:0"
    stats = np.array(meta["scaler"])
    inputs = [torch.as_tensor(v, device=device) for v in (data["start"][100:], data["goal"][100:], h, stats)]
    saved = prior.load(key, old["arrays"])
    heads = {arm: torch.as_tensor(v, device=device) for arm, v in zip(prior.ARMS, saved["heads"], strict=True)}
    if first is not None:
        heads["first"] = torch.as_tensor(first.copy(), device=device)
    outputs, calls = [], None
    for name, config in control.RULES.items():
        log, hooks = actor.budget(model)
        try:
            w = heads[config.head] if config.head and old["batch"] else None
            result = control.solve(model, *inputs, w, name)
        finally:
            for hook in hooks:
                hook.remove()
        check(tuple(map(len, log.values())) == (0, 5, 5, 10) and (calls is None or calls == log),
              "Extra prediction or actor call")
        calls = log
        outputs.append(result)
    arrays = {f: torch.stack([v[f] for v in outputs]).cpu().numpy() for f in outputs[0]}
    cmd = arrays["commands"]
    check(np.array_equal(cmd[0], data["commands"][100:]) and
          np.array_equal(arrays["path"][0], data["path"][100:]), "Failed to reproduce Direct")
    for name, rule in control.RULES.items():
        j = ARMS.index(name)
        check(np.array_equal(cmd[j, :, :rule.start], cmd[0, :, :rule.start]), "Premature intervention")
        check(np.array_equal(arrays["proposals"][j, :, :rule.start+1],
                             cmd[0, :, :rule.start+1]), "Changed shared actor prefix")
    check(np.array_equal(arrays["path"][2], arrays["path"][0]) and
          np.array_equal(arrays["proposals"][2], cmd[0]), "Detached feedback mismatch")
    check(all(np.array_equal(cmd[ARMS.index(m), :, :3], cmd[1, :, :3])
              for m in ("detached", "actor_only", "predictor_only")), "Unpaired intervention")
    y = inverse_transform(cmd, stats)
    proposal = inverse_transform(arrays["proposals"], stats)
    limit = float(np.sqrt(np.mean(stats[1]**2)))
    check(np.linalg.norm(y.astype(float)-proposal, axis=-1).max() < limit+1.e-6, "Out of bounds")
    old_action = saved["physical"][prior.ARMS.index("adaptive")]
    arrays.update(physical=np.concatenate([y, old_action[None]]), slots=ids)
    check(all(np.isfinite(t).all() for t in arrays.values()) and
          (old["batch"] or (arrays["physical"] == y[:1]).all()), "Nonfinite or invalid initial plan")
    return arrays, calls, saved["heads"][prior.ARMS.index("adaptive")] if old["batch"] == 1 else first


def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    old = read(prior.OUTPUT)
    audit = read(past.OUTPUT)
    check(old["code"] == prior.versions() and old["gpu"] == gpu and
          audit["code"] == e1.sha256_file(Path(past.__file__)) and audit["parent"] == e1.sha256_file(prior.OUTPUT),
          "Missing earlier weights")
    CACHE.mkdir(parents=True, exist_ok=True)
    inputs, _ = prior.history.old.regression.prior.inputs()
    setup, panels = versions(), {}
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", weight)
            expected = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to("cuda:0")
            for group, k, keys in prior.history.batches(inputs):
                if k != weight:
                    continue
                first = None
                for j, key in enumerate(keys):
                    meta = inputs[key]
                    row = old["panels"][key]
                    check(meta["checkpoint"] == expected and row["batch"] == j, "Wrong input")
                    if j == 1:
                        first = prior.load(key, row["arrays"])["heads"][prior.ARMS.index("adaptive")]
                    arrays, budget, first = cell(model, key, meta, row, first)
                    hashes = prior.store(CACHE/(key+".npz"), arrays, verify)
                    panels[key] = dict(panel=group, batch=j, draw=meta["draw"], weight=weight,
                                       replanned=len(arrays["slots"]), arrays=hashes, calls=budget)
                    print("Predictive steering", key, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(set(panels) == set(old["panels"]) and versions() == setup, "Changed parent")
    frames.save(OUTPUT, dict(panels=panels, code=setup, gpu=gpu, arms=list(ARMS),
                             configs={k: asdict(v) for k, v in control.RULES.items()},
                             scope="retrospective_pusht_prequential_prediction"), verify)
    print("Verified predictive plans", len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
