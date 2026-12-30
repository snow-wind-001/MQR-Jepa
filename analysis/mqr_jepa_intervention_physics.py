"""Independently reconstruct the actions and verify all training intervention trajectories."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_twins_physics as reference
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_intervention_physics as study

clips, sha, OUT = study.clips, study.sha, study.OUT


def physical() -> dict:
    path = OUT/"physics.json"
    check(read(OUT/"physics.verified.json") == {"record": sha(path)}, "Unconfirmed training trajectories")
    result = read(path)
    check(result["design"] == study.design() == read(OUT/"physics_design.json")
          and set(result["shards"]) == set(map(str, range(0, 4096, 16))), "Wrong collection")
    starts = [r for i in range(0, 4096, 16) for r in result["shards"][str(i)]["origins"]]
    check(starts == study.origins(False), "Training list changed")
    return result


def training() -> dict:
    """Allow use by the visual feature extractor only after both independent audits."""
    data = physical()
    path = OUT/"replay.json"
    receipt = read(path)
    check(read(OUT/"replay.verified.json") == dict(record=sha(path))
          and receipt["record"] == sha(OUT/"physics.json")
          and set(receipt["shards"]) == set(data["shards"])
          and all(receipt["shards"][k] == item["rows"] for k, item in data["shards"].items()),
          "Incomplete physical audit")
    return data


def inputs(f, windows: list) -> tuple:
    selected, actions, image = [], [], []
    for e, t in windows:
        i = int(np.asarray(f["ep_offset"][e]).item()) + t
        segment = slice(i, i+26)
        check(t >= 0 and t + 25 < int(f["ep_len"][e])
              and np.all(f["episode_idx"][segment] == e)
              and np.array_equal(f["step_idx"][segment].ravel(), np.arange(t, t+26)),
              "Incorrect source, time or trajectory boundary")
        selected.append([f["state"][i], f["state"][i+25]])
        actions.append(f["action"][i:i+25])
        image.append(f["pixels"][i])
    return np.stack(selected), np.stack(actions), digest(np.stack(image))


def assignments(commands: np.ndarray):
    """A second construction of the four branch actions and reset indices."""
    if commands.ndim != 3 or commands.shape[1:] != (25, 2) or not len(commands) or len(commands) % 2:
        raise ValueError("Unmatched commands")
    for j, u in enumerate(commands):
        v = np.vstack((u[:5], u[10:15], u[5:10], u[15:]))
        for k, origin in enumerate((j, j, j ^ 1, j ^ 1)):
            yield j, k, origin, (u if k % 2 == 0 else v)


def replay(job: tuple) -> tuple:
    from stable_worldmodel.envs.pusht.env import PushT

    i, states, actions, info = job
    if info is None:
        rows = study.twins.simulate(states, actions, 70979 - 60791)
    else:
        rows = {k: clips.load(study.CACHE/"physics"/str(i)/(k+".npy"), v)
                for k, v in info["rows"].items()}
    study.twins.validate(rows)
    check(len(rows["state"]) == len(states) == len(actions), "Incorrect branch count")
    env = PushT()
    try:
        for j, arm, origin, command in assignments(actions):
            reference.check_episode(env, states[origin], 70979+i+origin, command,
                                    {k: v[j, arm] for k, v in rows.items()})
    finally:
        env.close()
    return i, {k: digest(v) for k, v in rows.items()}


def audit(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    starts = study.origins(args.pilot)
    source = None if args.pilot else physical()
    jobs = []
    with h5py.File(clips.SOURCE, "r", swmr=True) as f:
        for i in range(0, len(starts), 16):
            windows = starts[i:i+16]
            s, u, x = inputs(f, windows)
            info = None
            if source is not None:
                info = source["shards"][str(i)]
                check((windows, digest(s), digest(u), x) == tuple(info[k] for k in
                      ("origins", "state", "command", "image")), "Wrong episode, camera or action")
            jobs.append((i, s, u, info))
    result = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for i, receipt in pool.map(replay, jobs):
            check(str(i) not in result, "Duplicate replay")
            result[str(i)] = receipt
            print("Rebuilt order intervention", i, flush=True)
    if not args.pilot:
        check(physical() == source and result == {k: v["rows"] for k, v in source["shards"].items()},
              "Incomplete independent replay")
        path = OUT/"replay.json"
        clips.save(path, dict(record=sha(OUT/"physics.json"), shards=result), args.verify)
        if args.verify:
            clips.save(OUT/"replay.verified.json", dict(record=sha(path)), False)
            training()
    print("Verified intervention replay", 4*len(starts), flush=True)


if __name__ == "__main__":
    audit(study.options(__doc__))
