"""Verify native LeWM CEM budgets, source splits, controls and real PushT hits."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_marker_panel import exact
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_lewm_pusht as run

motor = run.motor


def splits(details: dict, scale) -> dict:
    """Independent row/episode sampling and temporal energy with a SciPy transform."""
    from scipy.fft import dct
    train, held = run.restrictions()
    with h5py.File(run.DATA, "r", swmr=True) as f:
        length, offset = (f[k][:].astype(np.int64) for k in ("ep_len", "ep_offset"))
        episode, step = f["episode_idx"][:], f["step_idx"][:]
        valid = np.flatnonzero(step + 25 < length[episode])
        excluded = set(held)
        count = {}
        for part in ("public", "pilot", "dev"):
            pool = valid if part == "public" else valid[~np.isin(episode[valid], list(excluded))]
            selected = np.sort(np.random.default_rng(run.SEEDS[part]).choice(
                pool[:-1], size=run.COUNT[part], replace=False))
            source = np.c_[selected, episode[selected], step[selected]]
            check(digest(source) == details["common"]["groups"][part]
                  and not excluded.intersection(source[:, 1]), "Source overlap")
            if details["part"] == part:
                check(details["selection"] == source.tolist(), "Incorrect starting points")
                check(all(np.array_equal(f["step_idx"][i:i+26], np.arange(t, t+26))
                          for i, e, t in source), "Insufficient recording")
            excluded.update(source[:, 1])
            count[part] = len(set(source[:, 1]))
        support = sorted(set(train) - excluded)
        indices = np.concatenate([np.arange(offset[e], offset[e]+length[e]-25) for e in support])
        check(digest(indices) == details["common"]["training"] and len(indices) == details["common"]["n"],
              "Incorrect power window")
        actions = scale.transform(f["action"][:])
    sums = np.zeros(25)
    for i in range(0, len(indices), 16384):
        v = actions[indices[i:i+16384, None]+np.arange(25)].astype(float)
        sums += (dct(v, axis=1, type=2, norm="ortho")**2).sum((0, 2))
    peak = abs(sums / (2*len(indices)) - details["common"]["power"]).max()
    check(peak < 1.e-10, "Motion spectrum estimate mismatch")
    return dict(episodes=count, windows=len(indices), error=float(peak))


def summarize(group: dict, ids: np.ndarray) -> dict:
    """Paired actual hits. Cluster repeated starts by the source recording."""
    rng = np.random.default_rng(671490)
    unique, point = np.unique(ids, return_inverse=True)
    pick = rng.integers(len(unique), size=(10000, len(unique)))
    sizes = np.bincount(point)
    rows, contrasts = {}, {}
    for k, x in group.items():
        first = np.where(x["success"], x["hit"].argmax(0)+1, 0)
        check(np.all((first >= 0) & (first <= 50))
              and np.array_equal(x["alive"].sum(0), np.where(first, first, 50)), "Incorrect early stop")
        rows[k] = dict(success=int(x["success"].sum()), early=int((first[np.nonzero(first)] <= 25).sum()),
                       first=first.tolist(), executed=int(x["alive"].sum()),
                       solved=int(len(ids) + (x["alive"][25].sum() if len(x["alive"]) > 25 else 0)))
    for left, right in (("spectrum", "original"), ("spectrum", "orthogonal")):
        a, b = group[left], group[right]
        change = a["success"].astype(int) - b["success"].astype(int)
        common = min(len(a["alive"]), len(b["alive"]))
        active = a["alive"][:common] & b["alive"][:common]
        different = np.any(a["sent"][:common] != b["sent"][:common], axis=-1) & active
        clusters = np.bincount(point, weights=change).astype(int)
        draws = clusters[pick].sum(1) / sizes[pick].sum(1)
        check(np.all((change == 0) | different.any(0)), "Changed success without changed control")
        contrasts[right] = dict(saved=int((change>0).sum()), lost=int((change<0).sum()),
             changed=int(different.any(0).sum()), delta=float(change.mean()), p=exact(clusters.tolist()),
             interval=np.quantile(draws, [.025, .975]).tolist(), nonzero=int((clusters != 0).sum()))
    bound = 0.
    for i, q in enumerate(sorted(contrasts.values(), key=lambda v: v["p"])):
        bound = min(1., max(bound, (2-i)*q["p"]))
        q["holm"] = bound
    return dict(origins=len(unique), methods=rows, contrasts=contrasts)


class PhysicalReplay:
    """Only actual previously recorded controls may be sent to the replay environment."""
    def __init__(self, x):
        self.x, self.at = x, 0

    def set_env(self, env):
        self.env = env

    def get_action(self, info):
        if self.at == 0:
            check(np.array_equal(info["pixels"][:, -1], self.x["pixels"])
                  and np.array_equal(info["goal"][:, -1], self.x["goal"]), "Wrong first frame")
        row = self.x["sent"][self.at].copy()
        self.at += 1
        return row


def stages(x: dict, scale, mode: str, power: torch.Tensor, seed: int) -> list:
    paths = []
    gen = torch.Generator(device="cuda:0").manual_seed(seed)
    for index in range(1 + int(len(x["sent"]) > 25)):
        variables = {k: v for k, v in ((key[2:], value) for key, value in x.items()
                                      if key.startswith(str(index)+"_"))}
        start = 25*index
        ids = np.flatnonzero(x["alive"][start])
        means = variables["innovations"]
        check(np.array_equal(gen.get_state().numpy(), variables["rng"]) and len(means) == len(ids),
              "Restarted RNG, wrong order or missing row")
        request = scale.inverse_transform(variables["command"].reshape(-1, 2)).reshape(len(ids), 25, 2)
        limit = min(len(x["sent"]) - start, 25)
        for t in range(limit):
            live = x["alive"][start+t, ids]
            check(np.array_equal(request[live, t], x["sent"][start+t, ids[live]]),
                  "Different executed actions from the optimized mean")
        m = motor.mapping(mode, power).cpu().numpy()
        decoded = np.einsum("kt,ntd->nkd", m.astype(float), means.reshape(-1, 25, 2)).reshape(means.shape)
        check(np.allclose(decoded, variables["command"], atol=5.e-6, rtol=1.e-6), "Mixed axes")
        points = []
        for j in range(len(ids)):
            if j == 0 or j == len(ids)-1:
                points.append((j, gen.get_state()))
            for _ in range(30):
                torch.randn(1, 300, 5, 10, generator=gen, device="cuda:0")
        paths.append((index, ids, points))
    return paths


@torch.inference_mode()
def official(x: dict, cfg, upstream, mode, power, solver_net, requests) -> int:
    """Use the released solver on fresh tensors. No recorder and no model wrapper for raw LeWM."""
    from gymnasium.spaces import Box
    from stable_worldmodel.solver.cem import CEMSolver
    plain = solver_net if mode == "original" else motor.Coordinates(solver_net, mode, power)
    solver = CEMSolver(plain, batch_size=1, num_samples=300, var_scale=1., n_steps=30, topk=30,
                       device="cuda:0", seed=cfg.seed)
    solver.configure(action_space=Box(-1., 1., (1, 2), dtype=np.float32), n_envs=1,
                     config=upstream.swm.PlanConfig(**cfg.plan_config))
    transform = upstream.img_transform(cfg)
    n = 0
    for i, ids, points in requests:
        for j, state in points:
            origin = int(ids[j])
            image = x["pixels"][origin] if not i else x["cameras"][4, origin]
            goal = x["goal"][origin]
            tensors = {k: transform(torch.from_numpy(v).permute(2, 0, 1))[None, None]
                       for k, v in (("pixels", image), ("goal", goal))}
            tensors["action"] = torch.zeros(1, 1, 2)
            solver.torch_gen.set_state(state)
            answer = solver.solve(tensors)
            check(np.array_equal(answer["actions"][0].numpy(), x[f"{i}_innovations"][j])
                  and np.array_equal(answer["var"][-1][0].numpy(), x[f"{i}_std"][j])
                  and answer["costs"][0] == x[f"{i}_cost"][j], "Changed public CEM")
            n += 1
    return n


@torch.inference_mode()
def main() -> None:
    args = run.options()
    upstream, cfg, dataset, scale, power, details = run.inputs(args)
    folder, cache = run.paths(args)
    run.validate_parent(args, details)
    record = signed(folder / "submitted.json")
    check(record["design"] == sha(folder / "design.json") and read(folder / "design.json") == details
          and set(record["records"]) == set(motor.BASIS), "Changed method or budget")
    source = splits(details, scale)
    net = run.released.model()
    group, trials = {}, {}
    for mode in motor.BASIS:
        x = run.archive.retrieve(cache / (mode+".npz"), record["records"][mode])
        actor = PhysicalReplay(x)
        replica = run.replay_world(upstream, cfg, dataset, details, actor)
        check(all(np.array_equal(v, x[k]) for k, v in replica.items()), "PushT replay differs")
        with h5py.File(run.DATA, "r", swmr=True) as f:
            idx = np.asarray(details["selection"])[:, 0]
            check(np.array_equal(x["pixels"], f["pixels"][idx])
                  and np.array_equal(x["goal"], f["pixels"][idx+25]), "Unpaired images")
        requests = stages(x, scale, mode, power, cfg.seed)
        trials[mode] = official(x, cfg, upstream, mode, power, net, requests)
        group[mode] = x
        print("Verified LeWM control", mode, trials[mode], flush=True)
    report = summarize(group, np.array(details["selection"])[:, 1])
    run.seal(folder / "audit.json", dict(submitted=sha(folder / "submitted.json"), checks=trials,
                                        source=source, **report), args.verify)


if __name__ == "__main__":
    main()
