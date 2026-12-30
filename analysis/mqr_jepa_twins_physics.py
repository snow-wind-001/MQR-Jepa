"""Re-execute every physical action from the assigned PushT rows and check every state."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_twins_physics as run

clips, sha, OUT, CACHE = run.clips, run.sha, run.OUT, run.CACHE


def native_hit(x: np.ndarray, g: np.ndarray) -> bool:
    diff = abs(g[4]-x[4])
    return bool(np.linalg.norm(g[:4]-x[:4]) < 20 and min(diff, 2*np.pi-diff) < np.pi/9)


def reconstruct(f, windows: list, pilot: bool) -> tuple:
    """Build each trajectory from a fresh HDF5 slice and read back every input identifier."""
    raw, states, images = [], [], []
    for e, t in windows:
        check(t >= 0 and int(f["ep_len"][e]) > t+25, "Wrong window")
        i = int(f["ep_offset"][e])+t
        segment = slice(i, i+26)
        check(np.all(f["episode_idx"][segment] == e)
              and np.array_equal(f["step_idx"][segment].ravel(), np.arange(t, t+26)),
              "Wrong physical index")
        states.append([f["state"][i], f["state"][i+25]])
        images.append(f["pixels"][i])
        raw.append(f["action"][i:i+25])
    s, x, u = map(np.asarray, (states, images, raw))
    plan, ledger = run.manifests()
    a = np.array(plan["normalization"]["mean"], dtype=np.float32)
    b = np.array(plan["normalization"]["std"], dtype=np.float32)
    reconstructed = ((u-a)/b).reshape(len(u), 5, 10)
    keys = ["fit-000"] if pilot else [f"evaluation-{j:03}" for j in range(6)]
    for folder, value, col in (("command", reconstructed, slice(5)), ("state", s, [0, 5]),
                               ("pixels", x, 0)):
        parts = [clips.load(clips.CACHE/folder/(k+".npy"), ledger["samples"][k][folder])[:, col]
                 for k in keys]
        check(np.array_equal(value, np.concatenate(parts)[:len(u)]), "Changed "+folder)
    return s, x, u


def check_episode(env, s: np.ndarray, seed: int, commands: np.ndarray, saved: dict) -> None:
    env.reset(seed=seed)
    env._set_state(s[0].copy())
    env._set_goal_state(s[1].copy())
    first = 0
    check(np.array_equal(commands, saved["actions"]), "Order or command source changed")
    for j in range(26):
        if j:
            _, _, success, truncated, _ = env.step(commands[j-1].copy())
        a, b = env.agent, env.block
        state = np.asarray([*a.position, *b.position, b.angle % (2*np.pi), *a.velocity])
        speed = [*b.velocity, b.angular_velocity]
        check(np.array_equal(state, saved["state"][j])
              and np.array_equal(speed, saved["velocity"][j]), "Different physical state")
        if not j % 5:
            check(np.array_equal(env.render(), saved["pixels"][j//5]), "Different physical RGB")
        if j:
            hit = native_hit(state, s[1])
            check(not truncated and hit == success == saved["hits"][j-1], "Wrong native event")
            if hit and not first:
                first = j
    check(saved["first"] == first, "Incorrect hit time")


def shard(i: int, record: dict) -> dict:
    return {k: clips.load(CACHE/"physics"/str(i)/(k+".npy"), v)
            for k, v in record["shards"][str(i)].items()}


def physics() -> dict:
    path = OUT/"physics.json"
    check(read(OUT/"physics.verified.json") == {"record": sha(path)}, "Missing second pass")
    result = read(path)
    check(result["setup"] == run.setup() and set(result["shards"]) == set(map(str, range(0, 372, 12)))
          and result["origins"] == run.manifests()[0]["windows"][4480:], "Wrong collection")
    return result


def audit(verify: bool, pilot: bool) -> None:
    from stable_worldmodel.envs.pusht.env import PushT
    import h5py
    import hdf5plugin  # noqa: F401

    record = None if pilot else physics()
    all_windows = run.manifests()[0]["windows"]
    windows = all_windows[:4] if pilot else all_windows[-372:]
    with h5py.File(clips.SOURCE, "r", swmr=True) as f:
        states, images, actions = reconstruct(f, windows, pilot)
    if not pilot:
        check([digest(t) for t in (states, images, actions)] ==
              [record[k] for k in ("state", "camera", "actions")], "Changed data")
    evidence = dict(shards={})
    # Reuse the same Pymunk environment across the check, resetting its space every time.
    env = PushT()
    try:
        for i in range(0, len(windows), 12):
            rows = run.simulate(states, actions, i) if pilot else shard(i, record)
            run.validate(rows)
            n = len(rows["hits"])
            check(n == (4 if pilot else 12), "Missing trajectories")
            for j in range(n):
                nominal = actions[i+j]
                swap = np.vstack((nominal[:5], nominal[10:15], nominal[5:10], nominal[15:]))
                for arm, (origin, command) in enumerate(((j, nominal), (j, swap),
                                                          (j ^ 1, nominal), (j ^ 1, swap))):
                    check_episode(env, states[i+origin], 60791+i+origin, command,
                                  {k: v[j, arm] for k, v in rows.items()})
            change = rows["state"][:, 0, 0]-states[i:i+n, 0]
            camera = rows["pixels"][:, 0, 0].astype(np.int16)-images[i:i+n]
            evidence["shards"][str(i)] = dict(
                first=rows["first"].tolist(), state_diff=change.tolist(),
                changed_channels=(camera != 0).sum((1, 2, 3)).tolist(),
                rgb_mae=abs(camera).mean((1, 2, 3)).tolist(),
                replay={k: digest(v) for k, v in rows.items()})
            print("Rebuilt physical twins", i, flush=True)
    finally:
        env.close()
    if not pilot:
        evidence["record"] = sha(OUT/"physics.json")
        check(physics() == record, "Changed submission")
        clips.save(OUT/"replay.json", evidence, verify)
        if verify:
            clips.save(OUT/"replay.verified.json", {"record": sha(OUT/"replay.json")}, False)
    print("Verified physical replay", len(windows), 4, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    audit(args.verify, args.pilot)
