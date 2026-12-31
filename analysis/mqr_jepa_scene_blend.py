"""Audit independent PushT rankings and separately execute every submitted elite mean."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_scene_ranking as ranking
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_blend as run

NAMES = run.METHODS
CONTRASTS = (("mixed_pose", "pose_only"), ("ring", "mixed_pose"), ("penalty_pose", "pose_only"))


def row_scores(q: dict, a: dict, s: dict, cfg: dict, weights: dict, head, fit: dict, scale) -> np.ndarray:
    """Calculate scores in double precision without computing any ratios of submitted values."""
    ie = cfg["methods"].index("ring")
    ok = ranking.verify.read_patches(head, q["features"])[1].all()
    row = dict(q, ok=ok, elites=a["elite"][ie], stage=0)
    recipe = cfg["rules"]["ring"]
    _, repaired, r, _ = ranking.verify.scores(row, np.zeros(2), scale, head,
                                              weights["ring"], fit["response"], recipe, None)
    raw = np.square(q["path"][:, -1].astype(float)-q["goal"]).sum(1)
    gap = np.square(q["path"][:, -1].astype(float)-a["forecasts"][ie]).sum(1)*.16
    full = .8*raw+.2*repaired
    code = np.stack([raw, full-gap, raw+gap, full])
    geometry = (1.+r.clip(0., 25.))**.125
    scores = np.concatenate([code, code*geometry])
    check(np.max(abs(s["scores"]-scores)/(1.+abs(scores))) < .002, "Independent scores differ")
    # Check the actual topk in GPU precision. Differences under a separate
    # reconstruction are retained by sensitivity(), not used to replace any command.
    action = torch.as_tensor(q["commands"], device="cuda:0")
    idx = torch.as_tensor(s["scores"], device="cuda:0").topk(30, largest=False, dim=1).indices
    mean = torch.stack([action[v].mean(0) for v in idx]).cpu().numpy()
    actual = scale.inverse_transform(mean.reshape(-1, 2)).reshape(len(NAMES), 25, 2)
    check(np.array_equal(idx.cpu().numpy(), s["elite"]) and np.array_equal(mean, s["means"])
          and np.array_equal(actual, s["queues"]), "Unmatched elite action")
    return scores


def swaps(elites: np.ndarray, comparison: np.ndarray) -> np.ndarray:
    """Number entering a set of 30. Ordering within the set is ignored."""
    return np.array([np.count_nonzero(~np.isin(a, b)) for a, b in zip(elites, comparison, strict=True)])


def sensitivity(value: dict, reference: np.ndarray, success: np.ndarray) -> dict:
    scores, elite = value["scores"], value["elite"]
    ordering = np.argsort(reference, axis=1, kind="stable")[:, :30]
    check(scores.shape == reference.shape == (len(elite), len(success)), "Invalid independent scores")
    compared = ranking.concordance(reference, success)
    bound = np.sort(scores, axis=1)[:, 29:31]
    return dict(gap=bound[:, 1]-bound[:, 0], changed_top=elite[:, 0] != ordering[:, 0],
                replaced=swaps(elite, ordering), metric=abs(compared-ranking.concordance(scores, success)),
                max_rel=(abs(scores-reference)/(1.+abs(reference))).max(1))


def execute(env, origin: np.ndarray, goal: np.ndarray, seed: int, queues: np.ndarray, verify: bool) -> tuple:
    first = np.zeros(len(queues), dtype=int)
    ends = []
    for i, actions in enumerate(queues):
        env.reset(seed=seed)
        env._set_state(origin.copy())
        env._set_goal_state(goal.copy())
        for t, action in enumerate(actions, 1):
            obs, _, done, timeout, _ = env.step(action.copy())
            pose = obs["state"]
            angle = abs(pose[4]-goal[4])
            valid = np.linalg.norm(pose[:4]-goal[:4]) < 20. and min(angle, 2.*np.pi-angle) < np.pi/9.
            check(bool(valid) == bool(done) and not timeout and np.isfinite(pose).all(), "Changed hit convention")
            if not first[i] and (valid if verify else done):
                first[i] = t
        ends.append(pose)
    return first, np.stack(ends)


def evaluate(decisions: dict, recorded: dict, old: dict, methods: list, first: np.ndarray,
             endpoints: np.ndarray, reference: np.ndarray) -> dict:
    """The success of the selected average is observable only through a separate physical run."""
    ids = decisions["elite"]
    wins = recorded["first"][:300] > 0
    for k in set(methods).intersection(NAMES):
        i, j = NAMES.index(k), methods.index(k)
        check(first[i] == recorded["first"][300+j] and np.array_equal(endpoints[i], recorded["endpoints"][300+j])
              and np.array_equal(decisions["queues"][i], old["queues"][j])
              and np.array_equal(ids[i], old["elite"][j]), "Failed control replay")
    z = old["forecasts"][methods.index("original")].astype(float)
    v = old["forecasts"][methods.index("ring")].astype(float)
    actual = recorded["codes"]
    mse = np.square(np.stack([z, v, .8*z+.2*v])-actual).mean((1, 2))
    positions = np.arange(25) < np.minimum(np.where(first, first, 25), first[0] or 25)[:, None]
    changed = ((decisions["queues"] != decisions["queues"][0]).any(2) & positions).any(1)
    check(np.all((first == first[0]) | changed), "Different result with unchanged commands")
    return dict(auc=ranking.concordance(decisions["scores"], wins), won=first > 0, first=first,
                elite=wins[ids].mean(1), selected=wins[ids[:, 0]], mse=mse, changed=changed,
                gained=swaps(ids, np.broadcast_to(ids[0], ids.shape)), **sensitivity(decisions, reference, wins))


def report(items: list[dict], groups: np.ndarray, pilot: bool) -> dict:
    r = {k: np.stack([x[k] for x in items]) for k in items[0]}
    valid = np.isfinite(r["auc"][:, 0])
    check(np.array_equal(np.isfinite(r["auc"]), np.broadcast_to(valid[:, None], r["auc"].shape))
          and groups.shape == valid.shape, "Unpaired ranking")
    models = {}
    for i, k in enumerate(NAMES):
        models[k] = dict(success=int(r["won"][:, i].sum()), first=r["first"][:, i].tolist(),
                         auc=float(r["auc"][valid, i].mean()) if valid.any() else None,
                         best=int(r["selected"][:, i].sum()), fraction=float(r["elite"][:, i].mean()),
                         new_elites=float(r["gained"][:, i].mean()), changed=int(r["changed"][:, i].sum()),
                         stability=dict(max_error=float(r["max_rel"][:, i].max()),
                                        top=int(r["changed_top"][:, i].sum()),
                                        sets=int((r["replaced"][:, i] > 0).sum()),
                                        candidates=int(r["replaced"][:, i].sum()),
                                        nearest=float(r["gap"][:, i].min()),
                                        auc_max=float(r["metric"][valid, i].max()) if valid.any() else None))
    pairs = {}
    for metric, mask in (("auc", valid), ("won", np.ones(len(groups), bool))):
        a = r[metric][mask].astype(float)
        d = np.stack([a[:, NAMES.index(left)]-a[:, NAMES.index(right)] for left, right in CONTRASTS], 1)
        panel = ranking.comparison(d, groups[mask], pilot)
        for j, (left, right) in enumerate(CONTRASTS):
            name = f"{metric}-{left}-{right}"
            if panel is None:
                pairs[name] = None
                continue
            detail = dict(delta=float(panel["delta"][j]), p=float(panel["p"][j]), n=panel["n"],
                          clusters=panel["clusters"], interval=panel["ci"][j].tolist())
            if metric == "won":
                detail.update(saved=int((d[:, j] > 0).sum()), lost=int((d[:, j] < 0).sum()))
            pairs[name] = detail
    return dict(n=len(items), groups=len(np.unique(groups)), informative=int(valid.sum()), methods=models,
                mse=dict(zip(("frozen", "repaired", "mixed"), r["mse"].mean(0).tolist(), strict=True)),
                comparisons=pairs)


@torch.inference_mode()
def main() -> None:
    import cv2
    from stable_worldmodel.envs.pusht.env import PushT
    cv2.setNumThreads(1)
    args = run.pools.control.options()
    cfg, root, cache, old, spec = run.source(args)
    out, store = run.paths(args)
    sub = signed(out/"submitted.json")
    check(cfg == read(out/"design.json") and sub["design"] == sha(out/"design.json"), "Changed settings")
    base = signed(root/"audit.json")
    check(base["submitted"] == cfg["parent"] and set(sub["decisions"]) == set(old["pools"]),
          "Missing verified candidates")
    request = run.Namespace(part=args.part, pilot=int(bool(args.pilot)), foreground=True)
    _, _, _, scale, original, weights, head, fit = run.pools.control.setup(request)
    check(all(v == spec[k] for k, v in original.items()) and cfg["seed"] == spec["config"]["seed"],
          "Changed scene analysis")
    env = PushT()
    records, checks = [], {}
    try:
        with h5py.File(run.pools.base.DATA, "r", swmr=True) as f:
            for j, (idx, episode, t) in enumerate(cfg["selection"]):
                k = f"{j:03d}"
                q, a = run.read_pool(root, cache, old, j)
                s = run.archive.retrieve(store/(k+"-means.npz"), sub["decisions"][k])
                independent = row_scores(q, a, s, spec, weights, head, fit, scale)
                path = root/"checks"/(k+".json")
                row = signed(path)
                check(sha(path) == base["checks"][k] and row["parent"] == cfg["parent"] and row["slot"] == j
                      and f["episode_idx"][idx] == f["episode_idx"][idx+25] == episode
                      and f["step_idx"][idx] == t, "Different source observation")
                earlier = run.archive.retrieve(cache/(k+"-branches.npz"), row["arrays"])
                first, ends = execute(env, f["state"][idx], f["state"][idx+25], cfg["seed"]+j, s["queues"],
                                      args.verify)
                record = evaluate(s, earlier, a, spec["methods"], first, ends, independent)
                records.append(record)
                checks[k] = run.archive.retain(store/(k+"-replay.npz"), dict(first=first, ends=ends,
                                                scores=independent), args.verify)
                print("Checked independent mean executions", k, flush=True)
    finally:
        env.close()
    results = report(records, np.asarray(cfg["groups"]), bool(args.pilot))
    check(all(results["methods"][k]["first"] == base["methods"][k]["first"]
              for k in set(NAMES).intersection(spec["methods"])), "Changed prior results")
    run.seal(out/"audit.json", dict(submitted=sha(out/"submitted.json"), checks=checks, **results), args.verify)


if __name__ == "__main__":
    main()
