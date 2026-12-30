"""Verify causal Guarded A inputs and winning trajectories before comparing any intervention."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_block_control as blocks
from analysis import mqr_jepa_g1 as g1
from analysis import mqr_jepa_intact_guarded as guarded
from analysis.mqr_jepa_intact_audit import TRAIN, check, dev_starts, digest, executed, read, source_facts
from analysis.mqr_jepa_intact_recovery import initial_states
from experiments import mqr_jepa_guarded_prefix as run
from experiments.mqr_jepa_intact_eval import bind_gpu, sha256_file, write_json


def independent_sources(smoke: bool) -> dict:
    """Rebuild development origins from official, CLEAR and earlier exclusions."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    if smoke:
        return source_facts(run.HOME, "pusht", "dev", 12, [32171])
    old = blocks.sources(run.HOME, "pusht", "dev", 100, list(run.blocks.DRAWS))
    available = read(run.HOME/"cache/live-blocks-pusht-33127.json")["splits"]["train"]
    with h5py.File(run.HOME/"datasets/pusht_expert_train.h5") as f:
        lengths, offsets = (f[k][:].ravel().astype(np.int64) for k in ("ep_len", "ep_offset"))
        ids, u = f["episode_idx"][:].ravel(), f["action"][:]
    pool = sorted(i for i in available if lengths[i] > 25)
    sampled = np.random.default_rng(51283).choice(pool, 600, replace=False).tolist()
    train = sorted(set(available)-set(sampled))
    check(len(set(sampled)) == 600 and not set(sampled) & {e for v in old.values() for e, _ in v["starts"]},
          "Repeated source in second-plan comparison")
    active = u[np.isin(ids, train)]
    scale = StandardScaler().fit(active[np.isfinite(active).all(1)])
    result = {}
    for index, draw in enumerate((35101, 35203, 35309, 35411, 35521, 35623)):
        group = sorted(sampled[index*100:index*100+100])
        path = run.HOME/"cache"/f"guarded-prefix-pusht-{draw}.json"
        check(read(path) == dict(version=1, seed=51283, num_episodes=len(lengths),
              episode_lengths_sha256=sha256(lengths.tobytes()).hexdigest(), dataset_name="pusht_expert_train",
              splits=dict(train=train, test=group, val=sorted(set(range(len(lengths)))-set(train)-set(group)))),
              "Unexpected manifest")
        starts = dev_starts(group, lengths, 100, draw)
        history = np.zeros((100, 5, 2), dtype=np.float32)
        for i, (ep, step) in enumerate(starts):
            j = offsets[ep]+step
            if step:
                count = min(step, 5)
                history[i, -count:] = np.nan_to_num(u[j-count:j])
        result[draw] = dict(starts=starts, manifest_sha256=sha256_file(path),
                            action_statistics_sha256=digest(np.stack([scale.mean_, scale.scale_])),
                            initial_history_sha256=digest(history))
    return result


def rebuild_inputs(row: dict, arrays: dict) -> None:
    """Restore delivered commands, t=25 image and goal from the unmodified physical task."""
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    import stable_worldmodel as swm
    from stable_worldmodel.envs.pusht.env import PushT

    t = row["trace"]
    slots = np.flatnonzero(np.asarray(t["live_steps"]) > 25).tolist()
    check(slots == list(arrays.get("live", [])), "Wrong replan slots")
    if not slots:
        return
    actual = executed(row)
    mean, scale = np.array(t["primitive_mean_scale"])
    prev = actual[20:25, slots].transpose(1, 0, 2).copy()
    prev -= mean
    prev /= scale
    observations, goals = [], []
    states = initial_states(row, run.HOME)
    with h5py.File(run.HOME/"datasets/pusht_expert_train.h5") as f:
        for i in slots:
            unit = PushT()
            try:
                unit.reset(seed=row["eval_seed"]+i)
                x, y = states[i]
                unit._set_state(x)
                unit._set_goal_state(y)
                for action in actual[:25, i]:
                    _, _, terminal, truncated, _ = unit.step(action)
                    check(not terminal and not truncated, "Previously stopped slot")
                observations.append(unit.render().copy())
            finally:
                unit.close()
            ep, step = row["starts"][i]
            goals.append(f["pixels"][int(f["ep_offset"][ep])+step+25])
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    process = swm.policy.BasePolicy(transform={"pixels": transform})
    inputs = {"action": prev.reshape(len(slots), 1, 10)}
    for key, rgb in (("pixels", observations), ("goal", goals)):
        inputs[key] = process._prepare_info({"pixels": np.stack(rgb)[:, None]})["pixels"].numpy()
    for key, values in inputs.items():
        check(digest(values) == digest(arrays["input_"+key]) == t["solver_calls"][1]["inputs"][key],
              "Different observed "+key)


def check_search(actions: np.ndarray, costs: np.ndarray, generator: torch.Generator) -> None:
    """Recreate the three Gaussian grids, elite transitions and final mean exactly."""
    ref = torch.tensor(actions[0:1], device="cuda")
    mean = best = ref.clone()
    std = torch.full_like(mean, .25)
    for j in (0, 128, 256):
        noise = torch.randn((1, 128, 5, 10), generator=generator, dtype=torch.float32, device="cuda")
        candidates = noise*std[:, None]+mean[:, None]
        candidates[:, 0], candidates[:, 1] = ref, best
        check(np.array_equal(candidates[0].cpu().numpy(), actions[j:j+128]), "Changed reference candidate")
        cost = torch.tensor(costs[j:j+128], device="cuda")
        elite = candidates[0, torch.topk(cost, 16, largest=False).indices]
        mean = elite.mean(dim=0, keepdim=True)
        std = elite.std(dim=0, keepdim=True, unbiased=False).clamp(min=.0001, max=10.)
        best = torch.tensor(actions[np.argmin(costs[:j+128])][None], device="cuda")
    check(np.array_equal(mean[0].cpu().numpy(), actions[-1]), "Wrong final mean")


def audit_pair(folder: Path, seed: int, draw: int, facts: dict, versions: dict) -> dict:
    plain, logged = [run.check_path(folder, seed, draw, m, versions) for m in ("plain", "baseline")]
    for row in (plain, logged):
        guarded.validate(row, facts, run.HOME)
        upstream = run.HOME/"cache/upstream"/folder.name/(run.cell(folder, seed, draw, row["mode"]).stem+".txt.json")
        check(row["upstream_sha256"] == sha256_file(upstream), "Changed upstream file")
        actual = read(upstream)
        check(row["episode_successes"] == actual["metrics"]["episode_successes"]
              and row["starts"] == list(map(list, zip(actual["eval_episodes"], actual["eval_start_steps"], strict=True))),
              "Changed upstream score or assignment")
    guarded.same_prefix(plain, logged)
    check(plain["trace"] == logged["trace"] and plain["episode_successes"] == logged["episode_successes"],
          "Neutral trace changed the trajectory")
    g1.physics(logged, run.HOME)
    trace = logged["trace"]
    with np.load(run.HOME/logged["cache"], allow_pickle=False) as data:
        arrays = {k: data[k] for k in data}
    check({k: digest(v) for k, v in arrays.items()} == logged["array_digests"], "Changed collected tensors")
    commands = executed(logged)
    stats = np.asarray(trace["primitive_mean_scale"])
    check(digest(stats) == trace["action_statistics_sha256"], "Changed scaler")
    generator = torch.Generator(device="cuda").manual_seed(draw)
    for j, solve in enumerate(logged["selection"]):
        if j == 1:
            check(np.array_equal(generator.get_state().cpu().numpy(), arrays["generator"]),
                  "Different random prefix")
        for slot, entry in zip(solve["slots"], solve["decisions"], strict=True):
            data = arrays
            if j == 0:
                data = {f"{slot}_"+k: arrays[f"prefix_{slot}_"+k] for k in ("actions", "paths", "costs")}
                data[f"{slot}_goal"] = arrays["goals"][slot]
            actions, paths, costs, goal = guarded.pool_check(data, slot, entry)
            check_search(actions, costs, generator)
            k = entry["winner"]
            if not j:
                check(np.array_equal(paths[k], arrays["first_path"][slot]) and
                      np.array_equal(actions[k], arrays["initial_actions"][slot]), "Incorrect winning history")
            else:
                check(np.allclose(goal, arrays["goals"][slot], atol=1.e-4, rtol=1.e-4), "Changed goal")
            t = min(trace["live_steps"][slot]-25*j, 25)
            check(np.array_equal(guarded.inverse_transform(actions[k], stats)[:t],
                                 commands[25*j:25*j+t, slot]), "Different issued command")
    rebuild_inputs(logged, arrays)
    return {m: sha256_file(run.cell(folder, seed, draw, m)) for m in ("plain", "baseline")}


def audit(folder: Path, smoke: bool) -> dict:
    versions = run.versions()
    gpu = bind_gpu()
    facts = independent_sources(smoke)
    cells = list(product([3072] if smoke else TRAIN, facts))
    expected = {run.cell(folder, w, d, m).name for w, d in cells for m in ("plain", "baseline")}
    check({p.name for p in folder.glob("dev-pusht-*.json")} == expected
          == {p.name for p in (folder/"requests").glob("*.json")}, "Incomplete reference")
    checked = {}
    for weight, draw in cells:
        checked[f"{weight}_{draw}"] = audit_pair(folder, weight, draw, facts[draw], versions)
        print("Verified prefix", weight, draw, flush=True)
    return dict(scope="wiring" if smoke else "guarded_reference", releases=versions, gpu=gpu,
                checked=checked, source=sha256_file(Path(__file__)), inputs=facts, n=sum(len(x["starts"])
                for x in facts.values())*(1 if smoke else 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    root = args.smoke or run.OUTPUT
    path = root/"verified_prefix.json"
    record = audit(root, bool(args.smoke))
    record["inputs"] = {str(k): v for k, v in record["inputs"].items()}
    if path.exists() or args.verify:
        check(read(path) == record, "Changed prefix audit")
    else:
        write_json(path, record)
