"""Compare fixed 25-step imagined trajectories to the physical results of those exact commands."""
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
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_predictor_control import status
from experiments import mqr_jepa_imagined_diagnostic as study

fit, e1, learned = study.fit, study.e1, study.learned
OUT = study.BASE/"measurements.json"
SEED = 96317
ARMS = (*study.ARMS, "expert")
GROUP = 16


def play(args: tuple) -> tuple:
    """Fixed horizon only. Record hits but explicitly continue the unwrapped diagnostic."""
    from stable_worldmodel.envs.pusht.env import PushT

    start, goal, row, commands = args
    env = PushT()
    try:
        env.reset(seed=SEED+row)
        env._set_state(start)
        env._set_goal_state(goal)
        images = [env.render().copy()]
        states = [env._get_obs().copy()]
        reached = []
        for i, a in enumerate(commands, 1):
            obs, _, term, truncated, _ = env.step(a)
            state = obs["state"]
            predicted, _ = status(state, goal)
            check(predicted == bool(term) and not truncated, "Different PushT goal criterion")
            reached.append(predicted)
            if i % 5 == 0:
                images.append(env.render().copy())
                states.append(state.copy())
        check(len(reached) == 25 and np.isfinite(states).all(), "Incomplete trajectory diagnostic")
        return np.stack(images), np.stack(states), np.array(reached, dtype=bool)
    finally:
        env.close()


def inventory(gpu: str) -> tuple:
    panels, raw, manifest = learned.inventory(gpu)
    parent = read(study.OUT)
    check(parent["code"] == study.codes() and parent["gpu"] == gpu and parent["arms"] == list(study.ARMS)
          and parent["windows"] == manifest["windows"][4480:] and set(parent["proposals"]) == set(map(str, TRAIN))
          and all(set(g) == set(study.ARMS) for g in parent["proposals"].values()),
          "Incomplete proposal set")
    return panels, raw, manifest, parent["proposals"]


def validate_archive(archive, keys: np.ndarray, state: np.ndarray, actions: np.ndarray,
                     pixels: np.ndarray, raw_states: np.ndarray, cached: np.ndarray, scale: np.ndarray) -> None:
    """Confirm all six image/label pairs and each recorded outgoing command before replay."""
    n = len(keys)
    check(n > 0 and actions.shape == (n,25,2) and pixels.shape[:2] == state.shape[:2] == (n,6)
          and cached.shape == (n,5,10) and scale.shape == (2,2) and (scale[1] > 0.).all()
          and np.array_equal(state, raw_states), "Wrong state labels or unpaired sources")
    mean, std = scale.astype(actions.dtype)
    check(np.array_equal(((actions-mean)/std).reshape(n,5,10), cached), "Wrong expert action normalization")
    for k, x in zip(keys, pixels, strict=True):
        check(np.array_equal(archive["pixels"][k:k+26:5], x), "Archived sequence changed")


def data(archive, manifest: dict, raw: dict, pilot: bool) -> dict:
    rows = manifest["windows"][:GROUP] if pilot else manifest["windows"][4480:]
    keys = np.array([int(np.asarray(archive["ep_offset"][e]).item())+s for e,s in rows])
    states = np.stack([archive["state"][i:i+26:5] for i in keys])
    experts = np.stack([archive["action"][i:i+25] for i in keys])
    parts = ["fit" if pilot else "evaluation"]
    arrays = {"pixels": [], "state": [], "command": []}
    for key, _ in study.clips.batches():
        if key.split("-")[0] in parts:
            for field, items in arrays.items():
                original = study.clips.load(study.clips.CACHE/field/(key+".npy"), raw["samples"][key][field])
                items.append(original[:, :5 if field == "command" else 6].copy())
            if pilot:
                break
    cached = {k: np.concatenate(v)[:len(keys)] for k,v in arrays.items()}
    check(states.shape == (len(keys), 6, 7) and experts.shape == (len(keys), 25, 2)
          and np.isfinite(experts).all() and np.isfinite(states).all(),
          "Unpaired physical clips")
    info = manifest["normalization"]
    scale = np.array([info["mean"], info["std"]])
    validate_archive(archive, keys, states, experts, cached["pixels"], cached["state"], cached["command"], scale)
    return dict(states=states, expert=experts, original=cached["pixels"][:,0].copy(),
                expert_blocks=cached["command"], scale=scale)


@torch.inference_mode()
def reforecast(model, start: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Hold commands fixed, do not replan from the reset image or query a target."""
    check(blocks.shape == (len(start),5,10) and start.shape == (len(blocks),192)
          and start.dtype == blocks.dtype == np.float32, "Bad forecast pair")
    reference = learned.parent.pf.PredictorFusion("frozen").eval()
    outputs = []
    for idx in range(0, len(start), learned.MICRO):
        s = slice(idx,idx+learned.MICRO)
        initial = torch.zeros(len(start[s]),8,192,device=fit.DEVICE)
        initial[:,0] = torch.from_numpy(start[s].copy()).to(fit.DEVICE)
        cmd = torch.from_numpy(blocks[s].copy()).to(fit.DEVICE)
        outputs.append(reference.imagine(model,initial[:,0],cmd).cpu().numpy())
    return np.concatenate(outputs)


@torch.inference_mode()
def encode(model, processor, frames: np.ndarray) -> np.ndarray:
    """Run all 6 observed frames, including the restored start. No planner is updated."""
    check(frames.shape == (len(frames), 6, 224, 224, 3) and frames.dtype == np.uint8,
          "Wrong physical image shape")
    x = processor._prepare_info({"pixels": frames.reshape(-1, 1, 224, 224, 3)})["pixels"]
    outputs = []
    for batch in x.split(32):
        z = model.encode(dict(pixels=batch.to(fit.DEVICE)))["emb"]
        outputs.append(z.cpu().numpy())
    return np.concatenate(outputs).reshape(len(frames), 6, 192)


def observed(model, processor, data: dict, actions: np.ndarray, pool) -> dict:
    states = data["states"]
    check(actions.shape == (len(states), 25, 2) and np.isfinite(actions).all(), "Unpaired commands")
    captured = []
    for lo in range(0, len(states), GROUP):
        idx = range(lo, min(lo+GROUP, len(states)))
        tasks = [(states[j, 0], states[j, 5], j, actions[j]) for j in idx]
        rgb, physical, hits = [np.stack(values) for values in zip(*pool.map(play, tasks, chunksize=2), strict=True)]
        original = data["original"][lo:lo+len(rgb)]
        error = np.abs(rgb[:, 0].astype(np.int16)-original).mean((1, 2, 3))
        images = np.array([digest(v) for v in rgb])
        captured.append(dict(images=images, z=encode(model, processor, rgb), state=physical, hits=hits,
                             initial_rgb=np.array([digest(v[0]) for v in rgb]),
                             initial_rgb_mae=error))
    return {k: np.concatenate([r[k] for r in captured]) for k in captured[0]}


def path(weight: int, name: str) -> Path:
    return study.CACHE/"observed"/f"{weight}-{name}.npz"


def versions() -> dict:
    from stable_worldmodel.envs.pusht import env

    files = (Path(__file__), ROOT/"analysis/mqr_jepa_predictor_control.py",
             ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"analysis/mqr_jepa_imagined_alignment_protocol.md",
             ROOT/"analysis/mqr_jepa_imagined_measure.py", ROOT/"test_mqr_jepa_imagined_measure.py")
    return {**study.codes(), **{str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files},
            "physical_environment": e1.sha256_file(Path(env.__file__))}


def run(verify: bool, pilot: bool, workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = fit.bind()
    check(1 <= workers <= 10, "Wrong replay worker count")
    if pilot:
        panels, raw, manifest = learned.parent.training()
    else:
        panels, raw, manifest, receipts = inventory(gpu)
        boundary = versions()
    _, processor = learned.parent.tokens.preprocess()
    with h5py.File(study.clips.SOURCE, "r") as archive:
        src = data(archive, manifest, raw, pilot)
    with sdpa_kernel_context("math"), ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")) as pool:
        book = {}
        for w in TRAIN:
            panel = panels["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            frozen = fit.hashes(model)
            if pilot:
                a = observed(model, processor, src, src["expert"], pool)
                b = observed(model, processor, src, src["expert"], pool)
                check(all(np.array_equal(v, b[k]) for k,v in a.items()), "Measurements not reproducible")
                check(np.array_equal(reforecast(model, a["z"][:,0], src["expert_blocks"]),
                                     reforecast(model, b["z"][:,0], src["expert_blocks"])),
                      "Reset forecast not reproducible")
                print("Verified repeated expert diagnostic", len(src["expert"]))
                return
            records = {}
            inputs = {m: fit.retrieve(study.path(w, m), receipts[str(w)][m]) for m in study.ARMS}
            original = read(learned.parent.OUT)["panels"][str(w)]["frozen"]
            study.validate(inputs, original)
            teacher = fit.retrieve(learned.parent.CACHE/f"{w}-frozen.npz", original)
            base = None
            for m in ARMS:
                commands = (src["expert"] if m == "expert" else
                            inverse_transform(inputs[m]["actions"], src["scale"]))
                vals = observed(model, processor, src, commands, pool)
                blocks = src["expert_blocks"] if m == "expert" else inputs[m]["actions"]
                expected = teacher["roll"][:,:5] if m == "expert" else inputs[m]["prediction"]
                check(np.array_equal(reforecast(model, teacher["projected"][:,0], blocks), expected),
                      "Fixed command replay changed the archived forecast")
                vals["reset_prediction"] = reforecast(model,vals["z"][:,0],blocks)
                if base is None:
                    base = vals
                check(all(np.array_equal(base[k][:, 0], vals[k][:, 0]) for k in ("z", "state"))
                      and np.array_equal(base["initial_rgb"], vals["initial_rgb"])
                      and np.array_equal(base["initial_rgb_mae"], vals["initial_rgb_mae"]),
                      "Different restored start")
                if m == study.PRIMARY+"_off":
                    check(all(np.array_equal(v, base[k]) for k,v in vals.items()), "Disabled replica drift")
                records[m] = dict(commands=digest(commands), measured=fit.retain(path(w,m), vals, verify))
                print("Checked imagined response", w, m, flush=True)
            check(fit.hashes(model) == frozen, "Parameters changed during measurements")
            book[str(w)] = records
            del model, inputs, base
            gc.collect()
            torch.cuda.empty_cache()
    check(versions() == boundary, "Changed physical diagnostic")
    study.clips.save(OUT, dict(source=e1.sha256_file(study.OUT), code=boundary, gpu=gpu, seed=SEED,
                                source_state=digest(src["states"]), arms=list(ARMS), records=book), verify)
    print("Verified imagined physical responses", len(TRAIN)*len(ARMS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.verify, args.pilot, args.workers)
