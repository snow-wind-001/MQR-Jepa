"""Independently reconstruct the raw views, translations and actual native World trajectories."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_marker_response as math_check
from analysis import mqr_jepa_temporal_replan as native
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, read
from experiments import mqr_jepa_marker_live as run

policy, fork, source = math_check.run, run.fork, run.source


def same_action(row: dict, direct: dict) -> None:
    """A trajectory with unchanged physical requests must have the very same first hit."""
    run.base.reset.validate(row, direct.get("paired_reset"))
    a, b = executed(row), executed(direct)
    for i, (j, k) in enumerate(zip(row["trace"]["live_steps"], direct["trace"]["live_steps"], strict=True)):
        m = min(j, k)
        if np.array_equal(a[:m, i], b[:m, i]):
            check(j == k and row["episode_successes"][i] == direct["episode_successes"][i],
                  "Outcome changed at identical commands")


def rebuild(update: dict, values, previous: np.ndarray, scale: np.ndarray, mode: str) -> float:
    data = run.read_adjustment(update, len(previous), scale.shape[1])
    points = math_check.markers(values.pixels)
    limit = np.hypot(*scale[1, :2])/np.sqrt(2.)
    commands = np.stack([native.inverse(values.actions[:, j], scale) for j in (0, 1)], 1)
    weights = math_check.shape(values, mode)
    expected = [math_check.decision(p, h, u, w, limit, mode)
                for p, h, u, w in zip(points, previous, commands, weights, strict=True)]
    peak = 0.
    for k, v in zip(data._fields, zip(*expected, strict=True), strict=True):
        actual = getattr(data, k).numpy()
        if k in ("eligible", "command"):
            check(np.array_equal(actual, np.asarray(v)), "Live decision mismatch " + k)
        else:
            peak = max(peak, math_check.audit.gap(np.asarray(v), actual))
    return peak


def audit(row: dict, direct: dict, identity: dict, mode: str, env, archive) -> dict:
    run.validate(row, direct, identity, mode)
    same_action(row, direct)
    logs = row["trace"]["updates"]
    task, scale = row["task"], np.asarray(row["scale"])
    slots = np.flatnonzero(np.asarray(direct["trace"]["live_steps"]) > 25).tolist()
    starts = row["starts"]
    u = executed(row)
    previous = native.history(archive, starts, u.shape[2])
    x, g = [native.images(archive, starts, t) for t in (0, 25)]
    check(logs[0]["images"] == dict(pixels=digest(x), goal=digest(g))
          and logs[0]["history"] == digest(previous), "Changed first RGB or prehistory")
    rgb, gap = [], 0.
    for i, n in enumerate(row["trace"]["live_steps"]):
        def advance(count):
            return native.independent(env, task, archive, starts[i], i, row["eval_seed"], u[:count, i])

        if i in slots:
            hit, prefix = advance(25)
            check(len(prefix) == 25 and not hit, "First hit at or before the second solve")
            rgb.append(env.render().copy())
        hit, path = advance(n)
        position = np.asarray(row["physical"][i]["after"])
        check(len(path) == n and hit == row["episode_successes"][i]
              and fork.same_path(position, path, task), "World and independent native execution differ")
        if i in slots:
            check(fork.same_path(path[:25], prefix, task), "Mismatched rendered prefix")
        gap = max(gap, float(np.abs(position-path).max()))
    error = 0.
    if slots:
        y = np.stack(rgb)
        check(logs[1]["images"] == dict(pixels=digest(y), goal=digest(g[slots])),
              "Different replan observation")
        def pair(k: str) -> np.ndarray:
            first, second = (run.source.unpack_array(entry[k]) for entry in logs)
            return np.stack((first[slots], second), 1)
        seen = pair("seen")
        values = policy.inputs.Inputs(seen[:, :, 0], seen[:, :, 1], seen[:, :, 2:], pair("nominal"),
                                      np.stack((x[slots], g[slots], y), 1))
        error = rebuild(logs[1]["update"], values, previous[slots, -1], scale, mode)
    return dict(replanned=len(slots), path_gap=gap, formula_gap=error)


def pilot(task: str, mode: str, number: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    path = source.CACHE/"marker_live"/f"wiring{number}"/task/(mode+".json")
    row = read(path)["row"]
    _, _, config = source.specification("mesa", task, 1, "")
    w, draw = config["weights"][0], config["draws"][0]
    with h5py.File(source.clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as archive, \
            source.prior.simulator(task) as env, (policy.sim.paired(env) if task == "cube" else nullcontext()):
        direct, identity = source.references(config, task, w, draw, archive, True)[:2]
        check(direct["split"] == "dev", "Only old development inputs are permitted")
        record = audit(row, direct, identity, mode, env, fork.view(task, archive, row["starts"]))
    print("Verified independent World queue and native physics", task, mode, source.sha(path), record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--mode", choices=run.marker.MODES, default="ring")
    parser.add_argument("--pilot", type=int, required=True)
    options = parser.parse_args()
    check(options.pilot > 0, "Expected a positive pilot ID")
    pilot(options.task, options.mode, options.pilot)
