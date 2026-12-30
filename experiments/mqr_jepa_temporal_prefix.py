"""First 25 native steps under common temporal metrics, on assigned development starts."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import TRAIN, TASKS, check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_kernel_adjoint as kernel
from experiments import mqr_jepa_predictor_clips as clips
from mqr.jepa import temporal_trust as method

e1, sha = kernel.e1, kernel.sha
DEV = clips.OUT.parent
OUT, CACHE = DEV/"temporal-trust", clips.HOME/"cache/temporal-trust"
PREFIX = OUT/"prefix"
ARMS = ("direct", *method.MODES)
DATA = {
    "tworoom": ("tworoom-dev4b-nominal", 32223, "tworoom-dev2-ccw12/dev-tworoom-s3072-e32211-transport_command"),
    "pusht": ("pusht-check3-nominal", 32223, "pusht-check3-nominal/dev-pusht-s3072-e32223-frame_ring"),
    "reacher": ("reacher-control", 34031, "reacher-preflight-nominal/dev-reacher-s3072-e32171-frame_ring"),
    "cube": ("cube-preflight-nominal", 32171, "cube-preflight-nominal/dev-cube-s3072-e32171-frame_ring"),
}


def files(task: str, w: int, nvidia: bool = False) -> tuple:
    directory, draw, stats = DATA[task]
    if nvidia:
        check(task == "reacher", "Unexpected GPU rendering")
        directory = "reacher-native"
    stem = DEV/directory/f"dev-{task}-s{w}-e{draw}"
    return Path(str(stem)+"-direct.json"), Path(str(stem)+"-identity.json"), DEV/(stats+".json")


def cells(scope: str, pilot: bool) -> list:
    if scope == "cube":
        return [("cube", 3072)]
    check(scope == "planar", "Unexpected task scope")
    return [("pusht", 0)] if pilot else [(k, w) for k in DATA if k != "cube" for w in TRAIN]


def design(gpu: str, scope: str, pilot: bool) -> dict:
    paths = [Path(__file__), Path(method.__file__), ROOT/"mqr/jepa/orthogonal_innovation.py",
             ROOT/"test_mqr_jepa_temporal_trust.py", ROOT/"test_mqr_jepa_temporal_prefix.py",
             ROOT/"analysis/mqr_jepa_temporal_prefix.py", ROOT/"analysis/mqr_jepa_temporal_reference.py",
             ROOT/"analysis/mqr_jepa_temporal_trust_protocol.md", ROOT/"analysis/mqr_jepa_kernel_reference.py",
             ROOT/"analysis/mqr_jepa_kernel_adjoint.py", ROOT/"analysis/mqr_jepa_adjoint_control.py",
             ROOT/"analysis/mqr_jepa_consistency.py", ROOT/"mqr/jepa/adjoint_control.py",
             ROOT/"experiments/mqr_jepa_pusht_arrivals.py",
             Path(kernel.__file__), Path(kernel.physics.__file__), Path(e1.__file__),
             ROOT/"analysis/mqr_jepa_arrival_live.py", ROOT/"analysis/mqr_jepa_intact_guarded.py",
             ROOT/"analysis/mqr_jepa_intact_audit.py", Path(clips.__file__)]
    grid = cells(scope, pilot)
    for k, w in grid:
        paths.extend(files(k,w))
    return dict(gpu=gpu, grid=[list(p) for p in grid], arms=list(ARMS), primary="ring",
                upstream=kernel.panel.sources(), runtime=kernel.panel.environment(),
                manifest=sha(clips.HOME/"meta/e1_MANIFEST.json"),
                code={str(p.relative_to(ROOT)): sha(p) for p in paths})


def starts(task: str, w: int, nvidia: bool = False) -> tuple:
    direct, identity, stat = [read(p) for p in files(task, w, nvidia)]
    stats = np.asarray(stat["trace"]["primitive_mean_scale"])
    check(all(direct[k] == identity[k] for k in ("task", "train_seed", "eval_seed", "n_eval",
              "starts", "episode_successes", "checkpoint", "actuator", "statistics", "split"))
          and (direct["task"], direct["train_seed"], direct["eval_seed"], direct["n_eval"]) ==
          (task, w, DATA[task][1], 100)
          and direct["actuator"] == "nominal" and direct["split"] == "dev"
          and direct["statistics"] == "exclude_dev_and_reserved"
          and len({e for e,_ in direct["starts"]}) == 100 and direct["mode"] == "direct"
          and identity["mode"] == "identity", "Mismatched archived development controls")
    t, i = (v["trace"] for v in (direct, identity))
    check(all(t[k] == i[k] for k in ("initial_history_sha256", "solver_calls", "live_steps",
              "action_statistics_sha256")) and digest(executed(direct)) == digest(executed(identity))
          and digest(stats) == i["action_statistics_sha256"] and np.all(stats[1] > 0.),
          "Different nominal or normalizer")
    seen, nominal = [unpack_array(i[k][0] if k == "identity_latents" else i[k])
                     for k in ("identity_latents", "initial_blocks")]
    check(seen.shape == (100, 7, 192) and nominal.shape == (100, 5, 5*stats.shape[1])
          and digest(nominal) == i["solver_calls"][0]["plan_sha256"]
          and np.isfinite(nominal).all() and np.isfinite(seen).all(), "Bad nominal trajectory")
    physical = inverse_transform(nominal, stats)
    previous = executed(direct)
    for j, stop in enumerate(t["live_steps"]):
        n = min(stop, 25)
        check(np.array_equal(physical[j, :n], previous[:n, j]), "Different initial delivery")
    return direct, stats, seen, nominal


def graph(model, seen: np.ndarray, blocks: np.ndarray, device: str) -> tuple:
    observed, u = [torch.as_tensor(v, device=device) for v in (seen, blocks)]
    z, a = observed[:, :1].contiguous(), torch.zeros_like(u[:, :1])
    leaves = []
    for i in range(5):
        leaf = u[:, i].contiguous().detach().requires_grad_()
        leaves.append(leaf)
        z,a = model.rollout_one_step(z, leaf, a, model.predictor.pos_embedding.size(1))
    check(torch.equal(z[:, 1:], observed[:, 2:]), "Changed archived proposal")
    return method.Path(observed[:, 0], z[:, 1:], torch.stack(leaves, 1)), observed[:, 1], leaves


def solve(model, seen: np.ndarray, blocks: np.ndarray, device: str) -> dict:
    path, target, leaves = graph(model, seen, blocks, device)
    backward = method.derivative(path, target, leaves)
    result = {}
    for mode in method.MODES:
        data = method.apply(path, backward, mode)
        result[mode] = {k:v.cpu().numpy() for k,v in data._asdict().items()}
    return result


@contextmanager
def simulator(task: str):
    if task != "cube":
        with kernel.physics.simulator(task) as env:
            yield env
        return
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv
    env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224, height=224,
                  visualize_info=False, terminate_at_goal=True)
    try:
        yield env
    finally:
        env.close()


def initial(task: str, archive, origin: list) -> tuple:
    if task != "cube":
        return kernel.physics.reset_pair(task, archive, origin)
    e,t = origin
    i = int(np.asarray(archive["ep_offset"][e]).item())+t
    return (archive["qpos"][i], archive["qvel"][i]), (archive["privileged_block_0_pos"][i+25],
                                                       archive["privileged_block_0_quat"][i+25])


def reset(env, task: str, pair: tuple, draw: int, slot: int) -> None:
    state, target = pair
    env.reset(seed=(draw if task == "pusht" else 11)+slot)
    if task == "reacher":
        env.set_state(*state)
        env.set_target_qpos(target)
    elif task == "cube":
        env.set_state(*state)
        env.set_target_pos(0, *target)
    else:
        env._set_state(state.copy())
        env._set_goal_state(target.copy())


def coordinates(env, task: str, obs) -> np.ndarray:
    if task == "pusht":
        return np.asarray(obs["state"])[:5].copy()
    if task == "reacher":
        return env.env.physics.data.qpos.copy()
    if task == "cube":
        return env._data.joint("object_joint_0").qpos.copy()
    return env.agent_position.numpy().copy()


def execute(env, task: str, pair: tuple, draw: int, slot: int, commands: np.ndarray) -> tuple:
    """Stop on the native event, retain actual coordinates only on the audit side."""
    reset(env, task, pair, draw, slot)
    points = []
    for u in commands:
        obs, _, hit, truncated, _ = env.step(u.copy())
        check(not truncated, "Unexpected episode termination")
        points.append(coordinates(env, task, obs))
        if hit:
            break
    return bool(hit), np.asarray(points, dtype=np.float64)


def run_native(env, archive, base: dict, stats: np.ndarray, plans: dict) -> dict:
    task, draw = base["task"], base["eval_seed"]
    result = {}
    for name in ARMS:
        u = inverse_transform(plans[name], stats)
        stops, wins, trace = [], [], []
        for slot, origin in enumerate(base["starts"]):
            reset_pair = initial(task, archive, origin)
            hit, path = execute(env, task, reset_pair, draw, slot, u[slot])
            if name == "direct":
                t = base["trace"]["live_steps"][slot]
                check(len(path) == min(t, 25) and hit == (t<=25 and bool(base["episode_successes"][slot])),
                      "Development prefix differs from original")
            stops.append(len(path))
            wins.append(hit)
            trace.append(np.pad(path, ((0, 25-len(path)), (0, 0)), mode="edge"))
        result[name] = dict(stops=np.array(stops), hits=np.array(wins), positions=np.stack(trace))
        print("Submitted temporal prefix", task, base["train_seed"], name, flush=True)
    return result


def root(scope: str, pilot: bool) -> tuple:
    cache = CACHE/"prefix"/("pilot" if pilot else "native")/scope
    return cache if pilot else PREFIX/scope, cache


def repeat_positions(path: Path, actual: np.ndarray, first: str) -> dict:
    """Keep both Cube integrations. Only continuous object coordinates have a tolerance."""
    old = clips.load(path, first)
    check(old.shape == actual.shape and old.dtype == actual.dtype and np.isfinite(actual).all(),
          "Mismatched Cube paths")
    gap = float(np.max(np.abs(old-actual)))
    check(gap <= 1.e-8, "Changed Cube positions")
    second = clips.array(path.with_name("positions_repeat.npy"), actual, False)
    return dict(first=first, second=second, maximum=gap)


def collect(args) -> None:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    folder, cache = root(args.scope, args.pilot)
    config = design(gpu, args.scope, args.pilot)
    clips.save(folder/"design.json", config, args.verify)
    book = dict(design=sha(folder/"design.json"), batches={})
    repeated = {}
    if args.verify:
        prior = read(folder/"submitted.json")["batches"]
    with sdpa_kernel_context("math"):
        for task, w in cells(args.scope, args.pilot):
            base, stats, seen, commands = starts(task, w)
            with kernel.load_model(evaluator, task, w) as model:
                forecast = solve(model, seen, commands, "cuda")
            del model
            torch.cuda.empty_cache()
            plans = dict(direct=commands, **{k:v["actions"] for k,v in forecast.items()})
            with h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as f, simulator(task) as env:
                results = run_native(env, f, base, stats, plans)
            batch = kernel.name(task, w, base["eval_seed"])
            data = book["batches"][batch] = {}
            for k,v in results.items():
                rows = dict(v, **forecast.get(k, {"actions":commands}))
                if args.verify and task == "cube":
                    old = prior[batch][k]["positions"]
                    repeated.setdefault(batch, {})[k] = repeat_positions(
                        cache/batch/k/"positions.npy", rows.pop("positions"), old)
                data[k] = {a: clips.array(cache/batch/k/(a+".npy"), x, args.verify) for a,x in rows.items()}
                if args.verify and task == "cube":
                    data[k]["positions"] = old
    check(config == design(gpu, args.scope, args.pilot), "Changed temporal control sources")
    path = folder/"submitted.json"
    clips.save(path, book, args.verify)
    if args.verify:
        if repeated:
            clips.save(folder/"cube_positions.json", repeated, False)
        clips.save(folder/"submitted.verified.json", dict(record=sha(path)), False)
    print("Verified temporal prefix", args.scope, len(book["batches"]), flush=True)


def options(description: str):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--scope", choices=("planar", "cube"), default="planar")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--pilot", action="store_true")
    modes.add_argument("--verify", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    collect(options(__doc__))
