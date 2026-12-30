"""Check if a constant, causally available shift can preserve motion and aid the frozen actor."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_arrival_memory as prior
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_motion_joint as motion
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import actor_metric, arrival_translation as shift
from mqr.jepa.arrival_memory import Path as Imagined

METHODS = {("transverse_" if t else "")+m: (m, t) for t in (False, True) for m in shift.MODES}
NAMES = ("frozen", *METHODS)
PROTOCOL = ROOT/"analysis/mqr_jepa_translation_protocol.md"
OUTPUT = frames.OUT/"translation.json"
CACHE = enc.HOME/"cache/pusht-arrival-translation"


def version() -> dict:
    return {p.name: e1.sha256_file(p) for p in (
        PROTOCOL, Path(__file__), Path(shift.__file__), Path(motion.__file__), motion.OUTPUT,
        Path(metric.__file__), Path(actor_metric.__file__), metric.OUTPUT, prior.OUTPUT)}


def state(fits: dict) -> dict:
    result = {}
    for m, fit in fits.items():
        value = fit.coefficients()
        blocks = []
        for f in fit.blocks:
            arrays = (f.visual.gram, f.visual.rhs, f.motor.gram, f.motor.rhs, f.visual_energy, f.motor_energy)
            blocks.append(dict(reached=f.visual.count, live=f.motor.count,
                               hashes=[digest(v.cpu().numpy()) for v in arrays if v is not None]))
        result[m] = dict(coefficients=None if value is None else value.tolist(), stats=blocks, bytes=fit.nbytes)
    return result


def features(first: Imagined, current: Imagined) -> dict:
    return {name: shift.basis(current, first, mode, transverse=t) for name, (mode, t) in METHODS.items()}


@torch.no_grad()
def prepare(data: dict, n: int, fits: dict, model) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Read the original plans. Construct features once, at the first available prefix."""
    z, p, u, g = (torch.as_tensor(data[k], device=metric.DEVICE)
                  for k in ("start", "path", "commands", "goal"))
    slots = torch.as_tensor(data["slots"][n:], device=metric.DEVICE)
    first = Imagined(z[slots], p[slots], u[slots])
    current = Imagined(z[n:], p[n:, :1], u[n:, :1])
    x = features(first, current)
    shifts = [shift.offset(x[m], fit.coefficients()) for m, fit in fits.items()]
    applied = torch.stack([torch.zeros_like(z[n:]), *shifts])
    preds = p[None, n:]+applied[:, :, None]
    actions = []
    for k in range(1, 5):
        a = prior.actor(model, preds[:, :, k-1], g[n:], u[n:, k-1], k)
        check(float((a[0]-u[n:, k]).abs().max()) <= 1.e-4, "Changed original action")
        actions.append(a)
    return x, preds.permute(1, 2, 0, 3), torch.stack(actions, 2).permute(1, 2, 0, 3)


@torch.no_grad()
def learn(model, data: dict, x: dict, n: int, ok: np.ndarray, live: np.ndarray, fits: dict) -> dict:
    p, u, g, y = (torch.as_tensor(data[v][n:], device=metric.DEVICE)
                  for v in ("path", "commands", "goal", "observed"))
    counts = dict(rows=0, calls=0, backward=0)
    for i in range(4):
        reached, act = (torch.as_tensor(a[:, i], device=metric.DEVICE) for a in (ok, live))
        check(not (act & ~reached).any(), "Invalid action mask")
        if not reached.any():
            continue
        jac, error = None, None
        if act.any():
            last = model.action_encoder(u[act, i:i+1])[:, -1]
            target = g[act]

            def actor(z):
                return model.intent_actor.action_mean(z, model.goal_intent(z, target, 4-i), last)

            ref, jac = actor_metric.sensitivity(actor, p[act, i])
            error = actor(y[act, i])-ref
            counts["rows"] += len(error)
            counts["calls"] += 2
            counts["backward"] += ref.shape[-1]
        residual = y[reached, i]-p[reached, i]
        for m, fit in fits.items():
            fit.observe(i+1, x[m][reached], residual, act[reached], jac, error)
    return counts


def verify_reference(key, original, n, pred, actions, reached, live):
    with np.load(metric.CACHE/(key+".npz"), allow_pickle=False) as f:
        old = {k: f[k] for k in ("index", "plan", "k", "action", "live", "forecast")}
    check(all(digest(x) == original["arrays"][k] for k, x in old.items()), "Changed reference")
    use = old["plan"] == 1
    row, time = old["index"][use]-n, old["k"][use]-1
    counts = np.zeros_like(reached, dtype=int)
    np.add.at(counts, (row, time), 1)
    check(np.array_equal(reached, counts) and np.array_equal(old["live"][use], live[row, time]),
          "Activation masks differ")
    check(np.array_equal(pred[row, time, 0], old["forecast"][use, 0]), "Original states changed")
    target = np.zeros_like(actions[:, :, 0])
    active = time < 4
    i, t = row[active], time[active]
    target[i, t] = old["action"][use][active, -1]
    err = float(np.abs(actions[i, t, 0]-old["action"][use][active, 0]).max())
    check(err < 1.e-5, "Original actor mismatch")
    return target, err


def cell(key, meta, data, original, model, fits, steps, verify):
    n = len(steps)
    x, z, a = prepare(data, n, fits, model)
    pred, actions = z.cpu().numpy(), a.cpu().numpy()
    reached, live = (m[n:] for m in prior.masks(steps, data["plan"], data["slots"]))
    target, err = verify_reference(key, original, n, pred, actions, reached, live)
    motion_diff = np.diff(pred.astype(np.float64), axis=1)
    motion_error = float(np.abs(motion_diff-motion_diff[:, :, :1]).max())
    check(motion_error < 2.e-6, "Motion distortion exceeds roundoff")
    with patch.object(motion, "NAMES", NAMES):
        values = motion.metrics(data, steps, pred, actions, target)
    arrays = dict(forecasts=pred, commands=actions, **values)
    hashes = {k: digest(v) for k, v in arrays.items()}
    path = CACHE/(key+".npz")
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as loaded:
            check({k: digest(loaded[k]) for k in loaded.files} == hashes, "Cache changed")
    else:
        with path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
    report = dict(panel=meta["panel"], draw=meta["draw"], weight=meta["weight"], hashes=hashes,
                  motion_deviation=motion_error, actor_error=err)
    if meta["panel"] == "source":
        report["autograd"] = learn(model, data, x, n, reached, live, fits)
        report["estimate"] = state(fits)
    return report, values


def summarize(by_panel, earlier):
    summary = {}
    for panel, results in by_panel.items():
        s = {k: {m: float(np.mean([w["scores"][k][m] for w in results.values()])) for m in NAMES}
             for k in results["0"]["scores"]}
        if panel != "source":
            expected = earlier["panels"][panel]["macro"]
            check(all(abs(expected[k]["frozen"]-values["frozen"]) < 1.e-7 for k, values in s.items()),
                  "Different original actor scores")
        summary[panel] = dict(weights=results, macro=s)
    fork = all(summary[label]["macro"][k]["ring"] < summary[label]["macro"][k]["frozen"]
               for label in motion.PANELS for k in ("endpoint", "action"))
    return dict(results=summary, fork=fork)


def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu, sources = e1.bind_gpu(), version()
    original, earlier = read(metric.OUTPUT), read(motion.OUTPUT)
    inputs, hashes = prior.inputs()
    check(hashes == read(prior.OUTPUT)["inputs"] and earlier["code"] == motion.versions()
          and original["setup"] == metric.version() and original["gpu"] == gpu, "Different support")
    CACHE.mkdir(parents=True, exist_ok=True)
    panels, weights, results = {}, {}, {s: {} for s in frames.PANELS}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", w)
            sha = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(metric.DEVICE)
            fits = {m: shift.SharedShift() for m in METHODS}
            for label in frames.PANELS:
                records = []
                for key, meta in sorted(inputs.items(), key=lambda r: r[1]["draw"]):
                    if meta["weight"] != w or meta["panel"] != label:
                        continue
                    check(meta["checkpoint"] == sha, "Incorrect checkpoint")
                    data = enc.load(key, meta)
                    row = read(frames.DEV/frames.PANELS[label][0]/f"{key}-identity.json")
                    steps = np.asarray(row["trace"]["live_steps"])
                    panels[key], values = cell(key, meta, data, original["panels"][key], model,
                                               fits, steps, verify)
                    records.append(values)
                    print("Translation", key, flush=True)
                check(len(records) == 6, "Incomplete batch list")
                if label == "source":
                    weights[str(w)] = state(fits)
                check(state(fits) == weights[str(w)], "Changed frozen heads")
                with patch.object(motion, "NAMES", NAMES):
                    results[label][str(w)] = motion.aggregate(records, earlier["thresholds"][str(w)])
            del model, fits
            gc.collect()
            torch.cuda.empty_cache()
    check(len(panels) == 54 and sources == version(), "Incomplete or modified inputs")
    result = dict(scope="old_panels_shared_shift", code=sources, gpu=gpu, records=panels, heads=weights,
                  methods=list(NAMES), **summarize(results, earlier))
    frames.save(OUTPUT, result, verify)
    print("Checked translation", len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify)
