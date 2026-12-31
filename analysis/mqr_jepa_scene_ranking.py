"""Evaluate submitted scores on every common candidate, including counterfactual successes."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_scene_control as verify
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_ranking as run


def concordance(cost: np.ndarray, wins: np.ndarray) -> np.ndarray:
    """Per-method probability a success ranks ahead of a failure, with half credit for ties."""
    if (cost.ndim != 2 or cost.shape[1] != len(wins) or not np.isfinite(cost).all()
            or wins.ndim != 1 or wins.dtype != bool or not len(wins)):
        raise ValueError("Paired finite scores and binary outcomes required")
    if wins.all() or not wins.any():
        return np.full(len(cost), np.nan)
    delta = cost[:, wins, None].astype(float)-cost[:, None, ~wins]
    return ((delta < 0).mean((1, 2))+.5*(delta == 0).mean((1, 2)))


def comparison(x: np.ndarray, groups: np.ndarray, pilot: bool) -> dict | None:
    """Resample whole scene clusters. Within one scene all methods share the same rows."""
    if x.ndim != 2 or groups.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Invalid paired figure")
    if not len(x):
        return None
    ids, loc, sizes = np.unique(groups, return_counts=True, return_inverse=True)
    total = np.stack([x[loc == j].sum(0) for j in range(len(ids))])
    b = 200 if pilot else 10000
    sample = np.random.default_rng(601427).integers(len(ids), size=(b, len(ids)))
    ci = np.quantile(total[sample].sum(1)/sizes[sample].sum(1, keepdims=True), [.025, .975], axis=0)
    rng = np.random.default_rng(696421)
    it = 1000 if pilot else 100000
    hits = np.zeros(x.shape[1], dtype=np.int64)
    for _ in range(it//1000):
        signs = rng.integers(0, 2, (1000, len(ids)), dtype=np.int8)*2-1
        hits += (abs(signs.astype(float) @ total) >= abs(total.sum(0))-1.e-12).sum(0)
    return dict(n=len(x), clusters=len(ids), delta=x.mean(0), ci=ci.T, p=(hits+1)/(it+1))


def aggregate(rows: list[dict], names: list, groups: np.ndarray, pilot: bool) -> dict:
    """Keep all origins for elite execution, even those lacking a discordant candidate pair."""
    r = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    check(len(groups) == len(rows) and len(names) == r["won"].shape[1], "Inconsistent ranking panel")
    valid = np.isfinite(r["auc"][:, 0])
    check(np.array_equal(np.isfinite(r["auc"]), np.broadcast_to(valid[:, None], r["auc"].shape)),
          "Unmatched population")
    i = names.index("ring")
    pairs, totals = {}, {}
    for j, name in enumerate(names):
        delta = r["won"][:, i].astype(int)-r["won"][:, j].astype(int)
        totals[name] = dict(auc=float(r["auc"][valid, j].mean()) if valid.any() else None,
                            success=int(r["won"][:, j].sum()), first=r["first"][:, j].tolist(),
                            top1=int(r["best"][:, j].sum()), elite=float(r["elite"][:, j].mean()),
                            mse=float(r["mse"][:, j].mean()), changed=int(r["changed"][:, j].sum()),
                            saved=int((delta > 0).sum()), lost=int((delta < 0).sum()))
    primary, mechanism = {}, {}
    for k, mask in (("auc", valid), ("won", np.ones(len(valid), dtype=bool))):
        item = r[k][mask].astype(float)
        report = comparison(item[:, i:i+1]-item, groups[mask], pilot)
        for j, name in enumerate(names):
            if name == "ring":
                continue
            tag = k+"-"+name
            pairs[tag] = (None if report is None else
                          dict(delta=float(report["delta"][j]), p=float(report["p"][j]),
                               ci=report["ci"][j].tolist(), n=report["n"], clusters=report["clusters"]))
            # An absent endpoint cannot make the rest of the prespecified family smaller.
            value = 1. if report is None else pairs[tag]["p"]
            (primary if name == "original" else mechanism)[tag] = value
    for family in (primary, mechanism):
        for k, adjusted in holm(family).items():
            if pairs[k] is not None:
                pairs[k]["holm"] = adjusted
    count = r["successes"]
    return dict(n=len(valid), families=len(set(groups)), informative=int(valid.sum()),
                all_won=int((count == 300).sum()), all_failed=int((count == 0).sum()),
                failures=int((~r["usable"]).sum()), counts=count.tolist(), methods=totals, comparisons=pairs)


def scores(pool: dict, other: dict, submitted: dict, spec: dict, weights: dict, head, fit: dict,
           scale, model, transform, image: dict, index: int) -> tuple:
    """Recompute image and action observations, costs, all elite sets and their planned means."""
    q = dict(**pool, slot=index, stage=0)
    verify.captured(q, image, model, transform)
    commands = pool["commands"]
    u = scale.inverse_transform(commands.reshape(-1, 2)).reshape(300, 25, 2)
    check(np.array_equal(u, submitted["physical"]), "Changed command units")
    top = torch.tensor(submitted["scores"], device="cuda:0").topk(30, largest=False, dim=1).indices
    check(np.array_equal(top.cpu().numpy(), submitted["elite"]), "Mismatched elite order")
    raw = torch.tensor(commands, device="cuda:0")
    av = torch.stack([raw[index].mean(0) for index in top]).cpu().numpy()
    queues = scale.inverse_transform(av.reshape(-1, 2)).reshape(len(av), 25, 2)
    check(np.array_equal(queues, submitted["queues"]) and np.array_equal(av, submitted["means"])
          and np.array_equal(av[0], image["0_command"][index]), "Mismatched physical commands")
    measured, ok = verify.read_patches(head, q["features"])
    largest = 0.
    for j, name in enumerate(spec["methods"]):
        forecast = q["path"][:, -1].astype(float)
        if name == "original":
            target = q["raw"]
        elif name == "smooth":
            target = np.square(np.diff(u.astype(float), axis=1)).sum((1, 2))
        else:
            use = spec["rules"]["ring" if name == "wrong_goal" else name]
            check(not use["online"] or spec["pilot"], "Unexpected injection of later feedback")
            if name == "wrong_goal":
                features = np.stack((other["features"][0], pool["features"][1]))
                raw_cost = np.square(forecast-other["goal"]).sum(1)
                row = dict(q, features=features, goal=other["goal"], raw=raw_cost)
            else:
                row = q.copy()
            p, visible = verify.read_patches(head, row["features"])
            row.update(ok=visible.all(), elites=submitted["elite"][j])
            params = weights[use["variant"]]
            target, _, _, _ = verify.scores(row, np.zeros(2), scale, head, params, fit["response"], use, None)
            if use["code"] and visible.all():
                start = np.zeros((300, 2, 9))
                start[:, :, :2] = p[1, :4].reshape(2, 2)
                start[:, 1, 4:6] = p[1, 4:]
                g = verify.memory.ref.inputs(start, np.zeros((300, 2)), u.astype(float), *fit["response"])
                record = dict(geometry=g.astype("f"), dz=np.diff(row["path"], axis=1), world=row["path"][:, 1:])
                forecast = verify.memory.forward(record, params, use["variant"], use["mode"])[1][:, -1]
        for field, value in (("scores", target), ("forecasts", forecast)):
            gap = float(np.max(abs(submitted[field][j]-value)/(1.+abs(value))))
            check(np.isfinite(gap) and gap < .002, "Reconstructed cost or forecast differs")
            largest = max(largest, gap)
    return largest, bool(ok.all())


def physical(env, initial: np.ndarray, target: np.ndarray, seed: int, requests: np.ndarray,
             verify_steps: bool) -> tuple:
    """Branching diagnostics only. Score first passage separately from the continued trajectory."""
    if (requests.shape != (len(requests), 25, 2) or requests.dtype != np.float32
            or not np.isfinite(requests).all()):
        raise ValueError("Expected physical two-axis requests")
    first = np.zeros(len(requests), dtype=int)
    images = []
    endpoints = []
    for i, trial in enumerate(requests):
        env.reset(seed=seed)
        env._set_state(initial.copy())
        env._set_goal_state(target.copy())
        for j, action in enumerate(trial):
            obs, _, done, timeout, _ = env.step(action.copy())
            pos = obs["state"]
            angle = abs(target[4]-pos[4])
            hit = np.linalg.norm(target[:4]-pos[:4]) < 20. and min(angle, 2.*np.pi-angle) < np.pi/9.
            check(bool(hit) == bool(done) and not timeout and np.isfinite(pos).all(), "Different first passage")
            if not first[i] and (hit if verify_steps else done):
                first[i] = j+1
        if i < 300:
            images.append(env.render())
        endpoints.append(pos)
    return np.stack(images), first, np.stack(endpoints)


def encode(model, transform, images: np.ndarray) -> np.ndarray:
    x = torch.as_tensor(images).permute(0, 3, 1, 2)
    result = []
    for batch in x.split(64):
        frames = transform(batch).cuda()
        h = model.encoder(frames, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        result.append(model.projector(h).cpu().numpy())
    return np.concatenate(result)


def result(a: dict, code: np.ndarray, first: np.ndarray, usable: bool, names: list) -> dict:
    """Separate success of the refitted mean from success of its constituent actions."""
    w = first[:300] > 0
    select = a["elite"]
    i = names.index("ring")
    changed = []
    for j, (end, q) in enumerate(zip(first[300:], a["queues"], strict=True)):
        steps = min(end or 25, first[300+i] or 25)
        changed.append(not np.array_equal(q[:steps], a["queues"][i, :steps]))
        check(changed[-1] or end == first[300+i], "Outcome changed on identical active requests")
    mse = np.square(a["forecasts"].astype(float)-code).mean((1, 2))
    return dict(auc=concordance(a["scores"], w), successes=int(w.sum()), best=w[select[:, 0]],
                won=first[300:] > 0, elite=w[select].mean(1), mse=mse, first=first[300:],
                changed=np.array(changed), usable=usable)


@torch.inference_mode()
def main() -> None:
    import cv2
    from stable_worldmodel.envs.pusht.env import PushT

    cv2.setNumThreads(1)
    args = run.control.options()
    spec, original, weights, head, fit, scale, cfg, upstream = run.inputs(args)
    root, cache = run.paths(args)
    s = signed(root/"submitted.json")
    check(spec == read(root/"design.json") and s["design"] == sha(root/"design.json"), "Changed setup")
    n = len(spec["selection"])
    ref, location = run.control.reference(args.part)
    orig = run.archive.retrieve(location/"original.npz", signed(ref/"submitted.json")["records"]["original"])
    model = run.control.training.data.lewm.model()
    transform = upstream.img_transform(cfg)
    env = PushT()
    results, stamps, pools = [], {}, []
    for j in range(n):
        k = f"{j:03d}"
        path = root/"pools"/(k+".json")
        pool = signed(path)
        check(pool["slot"] == j and s["pools"][k] == sha(path) and pool["design"] == s["design"],
              "Misdirected proposals")
        pools.append(run.archive.retrieve(cache/(k+"-last.npz"), pool["arrays"]))
    try:
        with h5py.File(run.base.DATA, "r", swmr=True) as f:
            for j, (idx, episode, step) in enumerate(spec["selection"]):
                k = f"{j:03d}"
                file = root/"checks"/(k+".json")
                ready = file.with_suffix(".verified.json") if args.verify else file
                a = run.archive.retrieve(cache/(k+"-scored.npz"), s["scores"][k])
                check(f["episode_idx"][idx] == f["episode_idx"][idx+25] == episode
                      and f["step_idx"][idx] == step and np.array_equal(f["pixels"][idx], orig["pixels"][j])
                      and np.array_equal(f["pixels"][idx+25], orig["goal"][j]), "Different episode observations")
                if not (args.resume and ready.exists()):
                    error, ok = scores(pools[j], pools[j-1], a, spec, weights, head, fit, scale, model,
                                       transform, original, j)
                    queues = np.concatenate((a["physical"], a["queues"]))
                    rgb, first, endpoints = physical(env, f["state"][idx], f["state"][idx+25],
                                                     int(cfg.seed)+j, queues, args.verify)
                    stop = min(int(orig["alive"][:, j].sum()), 25)
                    check(np.array_equal(queues[300, :stop], orig["sent"][:stop, j]) and
                          first[300] == (stop if orig["hit"][:stop, j].any() else 0),
                          "Different original first passage")
                    codes = encode(model, transform, rgb)
                    saved = run.archive.retain(cache/(k+"-branches.npz"),
                                               dict(first=first, codes=codes, endpoints=endpoints), args.verify)
                    run.seal(file, dict(parent=sha(root/"submitted.json"), slot=j, error=error,
                                        ok=ok, frames=digest(rgb), arrays=saved), args.verify)
                    print("Checked physical branches", k, flush=True)
                certificate = signed(file) if args.verify else read(file)
                check(certificate["slot"] == j and certificate["parent"] == sha(root/"submitted.json"),
                      "Different source population")
                stamps[k] = sha(file)
                item = run.archive.retrieve(cache/(k+"-branches.npz"), certificate["arrays"])
                results.append(result(a, item["codes"], item["first"], certificate["ok"], spec["methods"]))
    finally:
        env.close()
    summary = aggregate(results, spec["methods"], np.asarray(spec["groups"]), bool(args.pilot))
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), checks=stamps, **summary), args.verify)


if __name__ == "__main__":
    main()
