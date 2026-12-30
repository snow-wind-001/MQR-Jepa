"""Paired PushT plans under sensor roll. No reward or camera label enters the solver."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read, digest, TRAIN
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_visual_failures import snapshot
from experiments import mqr_jepa_actor_control as actor
from experiments import mqr_jepa_temporal_planes as old

e1, enc, frames = old.e1, old.enc, old.frames
HOME = enc.HOME
CACHE = HOME/"cache/pusht-camera-development"
OUT = frames.DEV/"pusht-camera"
OUTPUT = OUT/"data.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_camera_data_protocol.md"
VIEWS = {"front": 0, "left": 20, "right": -20}


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(actor.__file__), Path(enc.__file__),
             ROOT/"analysis/mqr_jepa_visual_failures.py", ROOT/"test_mqr_jepa_camera_data.py")
    return {**old.versions(), **{str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}}


def sensor(raw: np.ndarray, degrees: int) -> np.ndarray:
    """Apply fixed roll to [N,224,224,3] camera frames, preserving the nominal byte sequence."""
    import cv2

    if raw.dtype != np.uint8 or raw.ndim != 4 or raw.shape[1:] != (224, 224, 3) or not len(raw):
        raise ValueError("Expected nonempty uint8 RGB batch")
    if not degrees:
        return raw.copy()
    matrix = cv2.getRotationMatrix2D((111.5, 111.5), degrees, 1.)
    return np.stack([cv2.warpAffine(rgb, matrix, (224, 224), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE) for rgb in raw])


def borders(raw: np.ndarray) -> np.ndarray:
    """Return the four margins' RGB means and spatial differences, [N,36]."""
    if raw.ndim != 4 or raw.shape[1:] != (224, 224, 3) or raw.dtype != np.uint8:
        raise ValueError("Border probe needs the original sensor bytes")
    parts = []
    for band in (raw[:, :12], raw[:, -12:], raw[:, :, :12], raw[:, :, -12:]):
        b = band.astype(np.float64)
        parts.extend(a.mean(axis=(1, 2)) for a in (b, abs(np.diff(b, axis=1)), abs(np.diff(b, axis=2))))
    return np.concatenate(parts, axis=1)


def inputs(archive, starts: list) -> tuple:
    """Separate the decision inputs from the private simulator reset conditions."""
    offsets = archive["ep_offset"][:].ravel()
    positions = [int(offsets[e])+t for e, t in starts]
    rgb = np.stack([archive["pixels"][j] for j in positions])
    goals = np.stack([archive["pixels"][j+25] for j in positions])
    env = [(archive["state"][j], archive["state"][j+25]) for j in positions]
    initial = np.zeros((len(starts), 5, 2), dtype=np.float32)
    for i, (j, (_, s)) in enumerate(zip(positions, starts, strict=True)):
        if s:
            n = min(5, s)
            initial[i, -n:] = np.nan_to_num(archive["action"][j-n:j])
    return rgb, goals, env, initial


def prefix(item: tuple) -> tuple:
    """Obtain only a real replan frame and audit metadata. No artificial post-stop image."""
    from stable_worldmodel.envs.pusht.env import PushT

    reset, seed, u = item
    env = PushT()
    try:
        env.reset(seed=seed)
        states = [snapshot(env)]
        env._set_state(reset[0])
        env._set_goal_state(reset[1])
        states.append(snapshot(env))
        for k, a in enumerate(u, start=1):
            _, _, term, trunc, _ = env.step(a)
            check(not trunc, "Unexpected truncation")
            states.append(snapshot(env))
            if term:
                return k, None, digest(np.asarray(states, dtype="<f8"))
        return 0, env.render().copy(), digest(np.asarray(states, dtype="<f8"))
    finally:
        env.close()


@torch.inference_mode()
def solve(model, processor, scale, x: np.ndarray, g: np.ndarray, prev: np.ndarray) -> tuple[dict, dict]:
    """Only public images and past five commands. Spy on existing forward outputs."""
    history = scale.transform(prev.reshape(-1, 2)).reshape(len(x), 1, 10)
    info = {"pixels": processor._prepare_info({"pixels": x[:, None]})["pixels"],
            "goal": processor._prepare_info({"pixels": g[:, None]})["pixels"],
            "action": torch.as_tensor(history)}
    record = dict(rgb=digest(x), goal=digest(g), issued=digest(prev),
                  inputs={k: e1.array_digest(v) for k, v in info.items()})
    latent, predicted = [], []
    rollover = model.rollout_one_step

    def capture(*args):
        state, u = rollover(*args)
        predicted.append(state[:, -1].clone())
        return state, u

    def output(module, args, result):
        latent.append(result.detach().clone())

    counts, hooks = actor.budget(model)
    hooks.append(model.projector.register_forward_hook(output))
    try:
        with patch.object(model, "rollout_one_step", capture):
            blocks = model.get_action(info, horizon=5)
    finally:
        for h in hooks:
            h.remove()
    check(tuple(map(len, counts.values())) == (2, 5, 5, 11) and len(latent) == 2 and len(predicted) == 5,
          "Changed planning budget")
    check(blocks.shape == (len(x), 5, 10) and torch.isfinite(blocks).all(), "Invalid Direct output")
    record.update(calls=counts, plan=digest(blocks.cpu().numpy()))
    arrays = dict(start=latent[0].cpu().numpy(), goal=latent[1].cpu().numpy(),
                  path=torch.stack(predicted, 1).cpu().numpy(), commands=blocks.cpu().numpy(),
                  previous=history[:, 0], rgb_mean=x.mean(axis=(1, 2)), borders=borders(x))
    return arrays, record


def collect(model, processor, scale, pool, source: tuple, draw: int, angle: int) -> tuple[dict, dict]:
    rgb, targets, private, previous = source
    stats = np.stack([scale.mean_, scale.scale_])
    x, goals = (sensor(a, angle) for a in (rgb, targets))
    first, a = solve(model, processor, scale, x, goals, previous)
    plan = inverse_transform(first["commands"], stats)
    tasks = [(v, draw+i, plan[i]) for i, v in enumerate(private)]
    results = list(pool.map(prefix, tasks, chunksize=3))
    slots = np.array([i for i, item in enumerate(results) if item[1] is not None], dtype=np.int64)
    check(len(slots) and all((n == 0) == (image is not None) for n, image, _ in results), "Invalid survival")
    y = sensor(np.stack([results[i][1] for i in slots]), angle)
    second, b = solve(model, processor, scale, y, goals[slots], plan[slots, -5:].copy())
    arrays = {k: np.concatenate([first[k], second[k]]) for k in first}
    arrays["slots"] = slots
    check(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite camera data")
    return arrays, dict(first=a, second=b, scale=stats.tolist(), stops=[v[0] for v in results],
                        states=[v[2] for v in results])


def compare_front(key: str, meta: dict, fields: dict, records: dict, raw: dict) -> None:
    """Require exact reproduction on normal input before using paired shifted data."""
    old_data = enc.load(key, meta)
    check(all(np.array_equal(fields[k], old_data[k]) for k in ("start", "goal", "previous", "commands", "path"))
          and np.array_equal(fields["slots"], old_data["slots"][100:]), "Nominal recurrence drift")
    trace = raw["trace"]
    check(records["stops"] == [n if n <= 25 else 0 for n in trace["live_steps"]], "Wrong prefix stop")
    for part, call in zip(("first", "second"), trace["solver_calls"], strict=True):
        log = records[part]
        check(log["plan"] == call["plan_sha256"] and log["inputs"] == call["inputs"], "Changed Direct tensors")
    old.history.old.before(key, fields | {"slots": old_data["slots"]}, meta)


def load(key: str, meta: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        fields = {k: f[k] for k in f.files}
    check({k: digest(t) for k, t in fields.items()} == meta["arrays"], "Camera observation drift")
    return fields


def main(verify: bool, pilot: bool, workers: int) -> None:
    gpu = e1.bind_gpu()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    check(1 <= workers <= 12 and not (verify and pilot), "Invalid camera run")
    table, _ = old.history.old.regression.prior.inputs()
    setup = versions()
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = evaluator.swm.policy.BasePolicy(transform={"pixels": transform})
    results = {}
    if not pilot:
        CACHE.mkdir(exist_ok=True, parents=True)
    with h5py.File(HOME/"datasets/pusht_expert_train.h5", "r") as f, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = enc.scaling(f, table)
        for w in TRAIN:
            policy = e1.checkpoint(HOME, "pusht", w)
            sha = e1.sha256_file(HOME/"checkpoints"/policy)
            model = evaluator.swm.wm.utils.load_pretrained(policy).eval().requires_grad_(False).to("cuda:0")
            for key, meta in sorted(table.items()):
                if meta["panel"] == "source" or meta["weight"] != w:
                    continue
                raw = read(frames.DEV/frames.PANELS[meta["panel"]][0]/f"{key}-identity.json")
                check(meta["checkpoint"] == sha and raw["eval_seed"] == meta["draw"], "Wrong weights or draw")
                source = inputs(f, raw["starts"])
                check(digest(source[3]) == raw["trace"]["initial_history_sha256"], "Incorrect history")
                for view, angle in VIEWS.items():
                    name = key+"-"+view
                    fields, records = collect(model, processor, scalers[meta["panel"]], pool, source, meta["draw"], angle)
                    if view == "front":
                        compare_front(key, meta, fields, records, raw)
                    if not pilot:
                        hashes = old.store(CACHE/(name+".npz"), fields, verify)
                        results[name] = dict(**records, arrays=hashes, original=key, panel=meta["panel"],
                                             weight=w, draw=meta["draw"], origins=raw["starts"], checkpoint=sha)
                    print("Paired camera observation", name, flush=True)
                if pilot:
                    return
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(setup == versions() and len(results) == 108, "Incomplete paired observations")
    frames.save(OUTPUT, dict(cells=results, gpu=gpu, code=setup, views=VIEWS, opencv=cv2.__version__,
                             simulator=version("stable-worldmodel")), verify)
    print("Checked paired camera observations", len(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    main(args.verify, args.pilot, args.workers)
