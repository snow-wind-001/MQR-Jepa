"""What can be decoded analytically from the five commands visible to PushT?"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest
from analysis.mqr_jepa_predictor_forecasts import target
from experiments import mqr_jepa_rgb_content as rgb

clips, sha = rgb.clips, rgb.sha
OUT = rgb.inputs.OUT / "velocity_boundary"
CACHE = rgb.inputs.CACHE / "velocity_boundary"
ORDERS = {"last": (4,), "recent": (3, 4), "all": (0, 1, 2, 3, 4),
          "swap": (0, 2, 1, 3, 4), "late": (0, 1, 2, 4, 3), "reverse": (4, 3, 2, 1, 0)}


def dynamics() -> tuple[float, float]:
    """Return the per-command coefficients in v' = alpha*v + beta*a."""
    dt, kp, kd = .01, 100., 20.
    step = np.array([[1 - dt**2*kp, dt*(1 - dt*kd)], [-dt*kp, 1 - dt*kd]])
    block = np.linalg.matrix_power(step, 10)
    return float(block[1, 1]), float(-100*block[1, 0])


def requests(x: np.ndarray, normalization: dict) -> np.ndarray:
    """Decode just the supplied preceding requests [batch, frames, 5, 2]."""
    mu, std = (np.asarray(normalization[k], dtype=float) for k in ("mean", "std"))
    if (x.ndim != 3 or x.shape[-1] != 10 or not x.size or not np.isfinite(x).all()
            or mu.shape != (2,) or std.shape != (2,) or not np.isfinite([mu, std]).all()
            or np.any(std <= 0)):
        raise ValueError("Expected complete, causally aligned action blocks")
    return x.reshape(*x.shape[:2], 5, 2).astype(float)*std + mu


def predict(x: np.ndarray) -> dict:
    """Return [B,T,2] velocities, assuming a zero initial speed at each window start."""
    if x.ndim != 4 or x.shape[2:] != (5, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite five-action histories")
    alpha, beta = dynamics()
    values = dict(zero=np.zeros_like(x[:, :, 0]), mean=x.mean(-2)*(beta/(1-alpha)))
    for key, order in ORDERS.items():
        kernel = beta*alpha**np.arange(len(order)-1, -1, -1)
        values[key] = np.einsum("...kd,k->...d", x[:, :, order, :], kernel)
    return values


def integrate(x: np.ndarray, initial: np.ndarray | float = 0.) -> np.ndarray:
    """Independent scalar substeps. Each target is relative to the latest position."""
    pos = np.zeros_like(x[..., 0, :], dtype=float)
    vel = pos + initial
    for command in np.moveaxis(x, -2, 0):
        goal = pos + 100*command
        for _ in range(10):
            vel += .01*(100*(goal - pos) - 20*vel)
            pos += .01*vel
    return vel


def environment() -> dict:
    """Check the installed engine with fresh controls, including the contact regime."""
    from stable_worldmodel.envs.pusht import env as native
    import pymunk
    env = native.PushT()
    worst = 0.
    samples = contacts = 0
    try:
        check(env.relative and (env.action_scale, env.dt, env.control_hz, env.k_p, env.k_v)
              == (100, .01, 10, 100, 20), "Different plant")
        alpha, beta = dynamics()
        rng = np.random.default_rng(15017)
        for i in range(32):
            env.reset(seed=5200+i)
            check(env.agent.body_type == pymunk.Body.KINEMATIC, "Different pusher")
            env.agent.velocity = tuple(rng.normal(0, 100, 2))
            for action in rng.uniform(-.35, .35, (10, 2)):
                before = np.array(env.agent.velocity)
                obs, _, done, truncated, _ = env.step(action)
                worst = max(worst, float(abs(obs["state"][-2:] - (alpha*before + beta*action)).max()))
                contacts += int(env.n_contact_points > 0)
                samples += 1
                if done or truncated:
                    break
    finally:
        env.close()
    check(worst < 1.e-9 and 0 < contacts < samples, "Missing contact diversity or unexpected dynamics")
    return dict(engine=sha(Path(native.__file__)), max_error=worst, steps=samples, contacts=contacts)


def design() -> dict:
    from stable_worldmodel.envs.pusht import env as native
    files = (Path(__file__), Path(__file__).with_name("mqr_jepa_velocity_boundary_protocol.md"),
             ROOT/"test_mqr_jepa_velocity_boundary.py", Path(rgb.__file__), clips.OUT/"clips.json",
             clips.OUT/"raw.json")
    return dict(files={p.name:sha(p) for p in files}, engine=sha(Path(native.__file__)),
                dynamics=list(dynamics()), method={k:list(v) for k,v in ORDERS.items()})


def visible(plan: dict, raw: dict) -> np.ndarray:
    past = [clips.load(clips.CACHE/"previous"/(k+".npy"), raw["samples"][k]["previous"])
            for k, _ in clips.batches() if k.startswith("evaluation-")]
    x = np.concatenate(past)
    check(x.shape == (372, 8, 10) and x.dtype == np.float32, "Different history")
    return requests(x, plan["normalization"])


def submission(verify: bool) -> None:
    plan, raw = rgb.registered(os.environ["CUDA_VISIBLE_DEVICES"])
    u = visible(plan, raw)
    signature = rgb.storage.retain(CACHE/"predictions.npz", predict(u), verify)
    rgb.seal(OUT/"predictions.json", dict(design=design(), inputs=digest(u), values=signature), verify)


def metrics(pred: np.ndarray, truth: np.ndarray, scale: np.ndarray) -> dict:
    """Normalize per coordinate using only the designated probe population."""
    check(pred.shape == truth.shape and truth.ndim == 3 and truth.shape[-1] == 2
          and scale.shape == (2,) and np.min(scale) > 0, "Misaligned errors")
    d = truth - pred
    e = np.square(d/scale).mean(-1)
    return dict(mse=float(e.mean()), rmse=float(np.mean(d*d)**.5), peak=float(abs(d).max()),
                first=float(e[:, 0].mean()), later=float(e[:, 1:].mean()) if e.shape[1] > 1 else None,
                by_frame=e.mean(0).tolist(), sources=e.mean(1).tolist())


def audit(verify: bool) -> None:
    parent = OUT/"predictions.json"
    record = rgb.verified(parent)
    plan, raw = rgb.registered(os.environ["CUDA_VISIBLE_DEVICES"])
    x = visible(plan, raw)
    check(record["design"] == design() and record["inputs"] == digest(x), "Different inputs")
    saved = rgb.storage.retrieve(CACHE/"predictions.npz", record["values"])
    check(set(saved) == set(ORDERS) | {"zero", "mean"}, "Missing methods")
    expected = {k:integrate(x[:, :, indices, :]) for k,indices in ORDERS.items()}
    expected["zero"] = np.zeros((372, 8, 2))
    expected["mean"] = integrate(np.repeat(x.mean(2, keepdims=True), 12, axis=2))
    differences = {k:float(np.max(abs(v - saved[k]))) for k,v in expected.items()}
    check(max(differences.values()) < 1.e-9, "Unreproduced command history")
    plant = environment()
    probe, truth = (target(part, raw) for part in ("probe", "evaluation"))
    check(rgb.verified(rgb.OUT/"scores.json")["labels"] ==
          dict(probe=digest(probe), evaluation=digest(truth)), "Unrecognized scoring windows")
    scale = probe[:, :, -2:].reshape(-1, 2).std(0)
    y = truth[:, :, -2:]
    scores = {k:metrics(p, y, scale) for k,p in saved.items()}
    conditional = metrics(integrate(x[:, 1:], y[:, :-1]), y[:, 1:], scale)
    check(record == rgb.verified(parent) and record["design"] == design(), "Design changed during audit")
    rgb.seal(OUT/"scores.json", dict(input=sha(parent), plant=plant, scale=scale.tolist(),
             scores=scores, checks=differences, diagnostic=conditional), verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "audit"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (audit if args.phase == "audit" else submission)(args.verify)
    print("Verified action history", args.phase, flush=True)
