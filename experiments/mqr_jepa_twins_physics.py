"""Four real PushT rollouts per command source, without loading a policy."""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_predictor_clips as clips

sha = clips.sha256_file
OUT = clips.OUT/"motion_content/twins"
CACHE = clips.CACHE/"motion_content/twins"
PROTOCOL = ROOT/"analysis/mqr_jepa_motion_twins_protocol.md"
SOURCE = "e32a450185cc1867150616a80065dbcbd81179a97351d10120fed2e971025b22"
ARMS = ("own", "own_swap", "partner", "partner_swap")
BATCH = 12


def manifests() -> tuple[dict, dict]:
    """The existing clip ledger is sufficient. Do not reconstruct any split here."""
    check(sha(clips.OUT/"raw.json") == SOURCE, "Unrecognized clips")
    raw = read(clips.OUT/"raw.json")
    check(raw["design"] == sha(clips.OUT/"clips.json"), "Changed windows")
    plan = read(clips.OUT/"clips.json")
    check(plan["splits"] == dict(fit=4096, probe=384, evaluation=372)
          and len(plan["windows"]) == len({e for e, t in plan["windows"]}) == 4852,
          "Sources must be disjoint by episode")
    return plan, raw


def setup() -> dict:
    from stable_worldmodel.envs.pusht import env

    files = [Path(__file__), PROTOCOL, Path(clips.__file__), ROOT/"analysis/mqr_jepa_twins_physics.py",
             ROOT/"test_mqr_jepa_twins_physics.py", ROOT/"analysis/mqr_jepa_intact_audit.py"]
    return dict(code={str(p.relative_to(ROOT)): sha(p) for p in files}, raw=SOURCE,
                env=sha(Path(env.__file__)), arms=list(ARMS), seed=60791, batch=BATCH,
                packages={k: version(k) for k in ("numpy", "pymunk", "pygame", "h5py")})


def initial(pilot: bool) -> tuple[list, np.ndarray, np.ndarray, np.ndarray]:
    """Read only the chosen windows. Validate t0, goal, actions and the previous clip cache."""
    import h5py
    import hdf5plugin  # noqa: F401

    plan, raw = manifests()
    origins = plan["windows"][:4] if pilot else plan["windows"][4480:]
    scale = [np.array(plan["normalization"][k], np.float32) for k in ("mean", "std")]
    starts, pictures, commands = [], [], []
    with h5py.File(clips.SOURCE, "r", swmr=True) as f:
        for key, section in clips.batches():
            if not (key == "fit-000" if pilot else key.startswith("evaluation-")):
                continue
            saved = raw["samples"][key]
            x, s, u = (clips.load(clips.CACHE/k/(key+".npy"), saved[k])
                       for k in ("pixels", "state", "command"))
            for j, (ep, t) in enumerate(plan["windows"][section][:4 if pilot else None]):
                check([ep, t] == origins[len(starts)] and 0 <= t and t+25 < int(f["ep_len"][ep]),
                      "Different origin or crossed boundary")
                lo = int(f["ep_offset"][ep])+t
                a = f["action"][lo:lo+25]
                check(a.shape == (25, 2) and a.dtype == np.float32 and np.isfinite(a).all()
                      and np.array_equal((a-scale[0])/scale[1], u[j, :5].reshape(25, 2)),
                      "Incorrect physical command or scale")
                check(np.array_equal(x[j, 0], f["pixels"][lo])
                      and np.array_equal(s[j, [0, 5]], f["state"][lo:lo+26:25]),
                      "Changed camera or state")
                starts.append(s[j, [0, 5]].copy())
                pictures.append(x[j, 0].copy())
                commands.append(a)
    check(len(starts) == len(origins) and len(origins) % 2 == 0, "Incomplete pairs")
    return origins, np.stack(starts), np.stack(pictures), np.stack(commands)


def intervention(commands: np.ndarray) -> np.ndarray:
    """[N,25,2] to [N,4,25,2] with only blocks two and three exchanged."""
    if (commands.ndim != 3 or commands.shape[1:] != (25, 2) or commands.dtype != np.float32
            or not np.isfinite(commands).all() or not len(commands) or len(commands) % 2):
        raise ValueError("Need matched float32 physical commands")
    swap = commands.reshape(-1, 5, 5, 2)[:, [0, 2, 1, 3, 4]].reshape(commands.shape)
    return np.stack((commands, swap, commands, swap), axis=1)


def episode(s: np.ndarray, a: np.ndarray, seed: int) -> dict:
    """Continue past a hit only to define a fixed-horizon counterfactual."""
    from stable_worldmodel.envs.pusht.env import PushT

    env = PushT()
    try:
        env.reset(seed=seed)
        env._set_state(s[0].copy())
        env._set_goal_state(s[1].copy())
        state = [env._get_obs()]
        images = [env.render().copy()]
        velocity = [(*env.block.velocity, env.block.angular_velocity)]
        hits = []
        for t, item in enumerate(a, 1):
            obs, _, hit, truncated, _ = env.step(item.copy())
            check(not truncated, "Truncated physical branch")
            hits.append(bool(hit))
            state.append(obs["state"])
            velocity.append((*env.block.velocity, env.block.angular_velocity))
            if t % 5 == 0:
                images.append(env.render().copy())
        return dict(state=np.stack(state), velocity=np.asarray(velocity), pixels=np.stack(images),
                    hits=np.asarray(hits), first=np.int16(hits.index(True)+1 if any(hits) else 0))
    finally:
        env.close()


def validate(rows: dict) -> None:
    n = len(rows["state"])
    shapes = dict(state=(26, 7), velocity=(26, 3), pixels=(6, 224, 224, 3),
                  hits=(25,), first=(), actions=(25, 2))
    check(n > 0 and not n % 2 and set(rows) == set(shapes), "Wrong physics panel")
    mate = np.arange(n) ^ 1
    for k, shape in shapes.items():
        data = rows[k]
        check(data.shape == (n, 4, *shape) and np.isfinite(data).all(), "Malformed "+k)
        if k == "first":
            continue
        end = {"pixels": 2, "actions": 5, "hits": 5}.get(k, 6)
        check(np.array_equal(data[:, ::2, :end], data[:, 1::2, :end]), "Order affected prefix "+k)
        if k in ("pixels", "state", "velocity"):
            check(np.array_equal(data[:, :2, 0], data[mate, 2:, 0]), "Different initial conditions")
    check(np.array_equal(rows["actions"], intervention(rows["actions"][:, 0])),
          "Changed manipulation")
    hits = rows["hits"]
    check(np.array_equal(rows["first"], np.where(hits.any(-1), hits.argmax(-1)+1, 0)),
          "Earliest hit mismatch")


def simulate(states: np.ndarray, actions: np.ndarray, first: int) -> dict:
    check(first % 2 == 0 and len(states) == len(actions), "Split a source pair")
    result = []
    for i, commands in enumerate(intervention(actions)):
        for j, a in enumerate(commands):
            row = i ^ (j//2)
            result.append(dict(episode(states[row], a, 60791+first+row), actions=a))
    rows = {k: np.stack([x[k] for x in result]).reshape(len(actions), 4, *np.shape(result[0][k]))
            for k in result[0]}
    validate(rows)
    return rows


def collect(verify: bool, pilot: bool) -> None:
    origins, s, x, a = initial(pilot)
    record = dict(setup=setup(), origins=origins, state=digest(s), camera=digest(x),
                  actions=digest(a), shards={})
    for i in range(0, len(a), BATCH):
        rows = simulate(s[i:i+BATCH], a[i:i+BATCH], i)
        if not pilot:
            record["shards"][str(i)] = {
                k: clips.array(CACHE/"physics"/str(i)/(k+".npy"), v, verify) for k, v in rows.items()}
        print("Submitted physical twins", i, flush=True)
    if not pilot:
        check(record["setup"] == setup(), "Experiment changed")
        clips.save(OUT/"physics.json", record, verify)
        if verify:
            clips.save(OUT/"physics.verified.json", {"record": sha(OUT/"physics.json")}, False)
    print("Verified physical twins", len(s), len(ARMS), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    collect(args.verify, args.pilot)
