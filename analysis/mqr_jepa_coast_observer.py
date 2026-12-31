"""Independently recover camera moments, readout fits and two-dimensional damped recursions."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_marker_response import post_states
from experiments import mqr_jepa_coast_observer as run

src, sha = run.src, run.sha


def camera(image: np.ndarray) -> tuple:
    pixels = np.argwhere(image[:, :, 0].astype(np.int32) > image[:, :, 2].astype(np.int32)+94)
    n = len(pixels)
    numerator = np.square(2*pixels-223).sum()
    value = 2*numerator/max(n, 1)/(95**2)-5/3
    return np.clip(value, -1., 1.), 64 <= n <= 2048


def interpolate(x: dict, bend: np.ndarray, mode: str) -> np.ndarray:
    """Explicitly solve each local, one-sample linear least-norm problem."""
    n = len(bend)
    if not n:
        return np.empty((0, 6))
    c0, c1 = bend.T
    if mode in ("mean", "ema"):
        return np.zeros((n, 6))
    if mode in ("end", "recent", "start"):
        return np.tile((c0 if mode == "start" else c1)[:, None], 6)
    clock = np.tile(np.arange(1, 6)[None, :, None]/5, (n, 1, 1))
    features = clock
    if mode != "time":
        ordered = np.concatenate((x["start"][:, None], x["pred"], x["measured"][:, None]), 1)
        p = np.diff(ordered.astype(float), axis=1)/np.sqrt(384.)
        u = x["normalized"].astype(float).reshape(n, 5, 5, 2).sum(2)/10
        h = post_states(u if mode == "command" else np.concatenate((p, u), 2), mode)
        h[:, :, -1] -= 1.
        features = np.concatenate((clock, h), 2)
    weights = np.stack([np.linalg.lstsq(f[-1:], np.ones(1), rcond=None)[0] for f in features])
    ratios = np.einsum("bij,bj->bi", features, weights)
    check(np.max(abs(ratios[:, -1]-1.)) < 1.e-13, "Did not fit observed endpoint")
    return np.column_stack((c0, c0[:, None]+(c1-c0)[:, None]*np.clip(ratios[:, :4], 0., 1.), c1))


def contractive(knots: np.ndarray, previous: np.ndarray, actual: np.ndarray, mode: str) -> tuple:
    """Use one ordinary implicit Euler contraction per substep, with no orthogonal ports."""
    n = len(actual)
    if not n:
        return np.empty((0, 2)), np.empty((0, 2))
    time = np.arange(-9.5, 50.)/10
    c = np.stack([np.interp(time, np.arange(6), y) for y in knots])
    d = np.zeros((n, 60, 2, 2))
    m = np.array([[.000976, .000189], [.000189, .000189]])
    q = m+c[..., None, None]*np.array([[.000548, .000274], [.000274, 0.]])
    if mode == "ema":
        d[:] = np.sqrt(.8)*np.eye(2)
    else:
        d[:] = np.linalg.solve(q+.0002*np.eye(2), q)
    issued = np.clip(np.concatenate((previous, actual), axis=1).astype(float), -1., 1.)
    complete, recent = np.zeros((n, 2)), np.zeros((n, 2))
    for j in range(60):
        u = issued[:, j//2]*.5
        complete = np.einsum("bij,bj->bi", d[:, j], complete+u)
        if j >= 50:
            recent = np.einsum("bij,bj->bi", d[:, j], recent+u)
    return (recent.copy() if mode == "recent" else complete), recent


def recover(x: dict, laws: list) -> dict:
    pairs = [camera(t) for t in np.stack((x["before"], x["after"]), 1).reshape(-1, 224, 224, 3)]
    n = len(x["queue"])
    valid = np.array([p[1] for p in pairs], bool).reshape(n, 2).all(1)
    bend = np.array([p[0] for p in pairs], float).reshape(n, 2)
    nodes, long, short = [], [], []
    for mode in run.model.METHODS:
        knots = interpolate(x, bend, mode)
        f, s = contractive(knots, x["previous"], x["first"], mode)
        nodes.append(knots)
        long.append(f)
        short.append(s)
    full = np.stack(long, 1)
    recent = np.stack(short, 1)
    queues = []
    for law in laws:
        s = full if law == "full" else full-recent
        delta = -s/np.maximum(5., np.linalg.norm(s, axis=-1, keepdims=True)/.12)
        delta[~valid] = 0.
        u = np.repeat(x["queue"][:, None], len(nodes), axis=1)
        u[:, :, :5] = u[:, :, :5].astype(float)+delta[:, :, None]
        queues.append(u)
    return dict(valid=valid, bend=bend, knots=np.stack(nodes, 1), full=full, recent=recent,
                plans=np.stack(queues, 1))


def audit(args) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    folder, cache = run.paths(args.pilot)
    spec = run.design(args.pilot, gpu)
    book = src.signed(folder/"submitted.json")
    check(read(folder/"design.json") == spec and book["design"] == sha(folder/"design.json"),
          "Incorrect observer controls")
    checks = {}
    for job in run.jobs(args.pilot):
        v, k, weight, first, location, data, starts, view, signature = job
        key = f"{v}-{k}"
        row = book["cells"][key]
        y = src.load(cache/key, row["arrays"])
        # Independent slices intentionally do not use the submission's field selection.
        obs = src.load(location/"visible"/k, data["policy"])
        frames = src.load(view, {"rgb":signature})["rgb"]
        ix = obs["slots"]
        z = obs["initial"][ix]
        x = dict(before=frames[ix], after=obs["observed"], measured=obs["current"][:, 0],
                 previous=obs["history"][ix], first=obs["command"][ix], queue=obs["queue"],
                 start=z[:, 0], pred=z[:, [2, 3, 4, 5]], normalized=obs["nominal"][ix])
        check(row["origins"] == digest(np.asarray(starts)) and row["slots"] == digest(ix)
              and row["weight"] == weight and row["inputs"] == {a:digest(b) for a, b in x.items()},
              "Different information used for momentum")
        ref = recover(x, spec["laws"])
        check(y.keys() == set(ref) | {"energy"} and np.max(y["energy"], initial=0.) < 1.e-12
              and np.array_equal(y["valid"], ref["valid"]) and digest(y["plans"]) == digest(ref["plans"]),
              "Actions not reproduced by plain damping")
        gap = {a:float(np.max(abs(y[a]-ref[a]), initial=0.)) for a in ("bend", "knots", "full", "recent")}
        check(max(gap.values()) < 1.e-11, "Interpolation or damping discrepancy")
        checks[key] = dict(n=len(ix), gap=gap, energy=float(np.max(y["energy"], initial=0.)),
                           requests=digest(ref["plans"]))
        print("Rebuilt momentum estimates", key, flush=True)
    check(spec == run.design(args.pilot, gpu) and book == src.signed(folder/"submitted.json")
          and checks.keys() == book["cells"].keys(), "Incomplete momentum audit")
    src.seal(folder/"audit.json", dict(source=sha(folder/"submitted.json"), cells=checks), args.verify)
    print("Verified plain-recursion equivalence", len(checks))


if __name__ == "__main__":
    audit(src.options())
