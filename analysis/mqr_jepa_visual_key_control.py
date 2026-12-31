"""Check Reacher time-key replacements by ordinary recurrences and independent physical replays."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_control as parent
from analysis import mqr_jepa_visual_keys as refs
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_key_control as run

NAMES = ("original", "ring", *run.METHODS)


def validate(raw: dict, plans: dict, observed: list, banks: dict, scale: np.ndarray) -> float:
    """Check the feedback boundary, state estimates, saturation and sign."""
    ids = np.flatnonzero(raw["alive"][25])
    x = dict(start=raw["0_path"][ids, 1], measured=raw["1_path"][:, 1],
             prediction=raw["0_path"][ids, 2:7], commands=raw["sent"][:25, ids].swapaxes(0, 1))
    check(np.array_equal(ids, plans["slots"]) and observed == [digest(v) for v in x.values()],
          "Invalid observation history")
    x = {k: v.astype(float) for k, v in x.items()}
    estimates = np.stack([refs.estimate(x, banks[k], *run.keys.VARIANTS[k])["residual"] for k in run.METHODS])
    error = float(np.abs(estimates-plans["residual"]).max())
    check(error < .0001, "Different residual command")
    u = raw["1_command"].reshape(-1, 25, 2).copy()
    u *= scale[1]
    u += scale[0]
    state = plans["residual"]
    delta = state/np.maximum(5., np.linalg.norm(state, axis=2, keepdims=True)/.12)
    target = np.repeat(u[None], len(estimates), axis=0)
    target[:, :, :5] = u[None, :, :5].astype(float)-delta[:, :, None]
    check(np.max(np.abs(plans["queues"]-target)) <= 1.2e-7
          and np.all(plans["queues"][:, :, 5:] == u[None, :, 5:]), "Illegal revision")
    return error


def reference(pilot: int, k: str, plan: dict) -> dict:
    """The frozen and ring policies were already physically submitted and verified."""
    root, cache = run.base.paths(int(bool(pilot)))
    path = root/"plans"/(k+".json")
    checkup = root/"checks"/(k+".json")
    row, filled = signed(path), signed(checkup)
    summary = signed(root/"audit.json")
    check(summary["checks"][k] == sha(checkup) and summary["names"] == list(parent.NAMES)
          and filled["plan"] == sha(path) == signed(root/"submitted.json")["panels"][k]
          and row["parent"] == plan["source"] and row["inputs"] == plan["observed"],
          "Different control history")
    t = run.archive.retrieve(cache/(k+"-execution.npz"), filled["trace"])
    check(t["first"].tolist() == filled["first"], "Unmatched archived hit log")
    return t


def execute(env, f, group: dict, raw: dict, plan: dict, baseline: dict, substeps: bool) -> dict:
    n = len(group["selection"])
    first = np.zeros((len(NAMES), n), dtype=int)
    sent = np.zeros((len(NAMES), n, 50, 2), dtype=np.float32)
    counts = np.zeros_like(first)
    kept = [0, parent.MAIN]
    first[:2], sent[:2], counts[:2] = (baseline[v][kept] for v in ("first", "sent", "ticks"))
    ids = plan["slots"]
    check(np.array_equal(np.flatnonzero((first[0] == 0) | (first[0] > 25)), ids), "Different survivors")
    for i, (idx, e, t) in enumerate(group["selection"]):
        check(idx == e*201+t and 0 <= t <= 175, "Invalid episode")
        slot = np.flatnonzero(ids == i)
        prefix = raw["sent"][:25, i]
        initial = f["qpos"][idx], f["qvel"][idx], f["qpos"][idx+25]
        unique = {}
        for j in range(len(run.METHODS)):
            u = np.concatenate([prefix, plan["queues"][j, slot[0]]]) if len(slot) else prefix
            code = u.tobytes()
            if code not in unique:
                unique[code] = parent.integrate(env, initial, group["seed"]+i, u, substeps)
            hit, ticks, impulse, _ = unique[code]
            check(np.array_equal(impulse, baseline["truth"][i]), "Mismatch at step 25")
            first[j+2, i], counts[j+2, i] = hit, ticks
            active = u[:hit or 50]
            sent[j+2, i, :len(active)] = active
    early = np.where(first <= 25, first, 0)
    check((early == early[0]).all(), "Changed first queue result")
    duration = np.where(first, first, 50)
    active = np.arange(50) < np.minimum(duration, duration[1])[:, :, None]
    changed = ((sent != sent[1]).any(-1) & active).any(-1)
    u = sent.clip(-1., 1.)
    force = ((u != u[1]).any(-1) & active).any(-1)
    check(np.all(force <= changed) and np.all((first == first[1]) | force), "Unexplained physical change")
    return dict(first=first, ticks=counts, sent=sent, changed=changed, force=force, clipped=baseline["clipped"])


def summary(items: list[dict]) -> dict:
    hits, changed, force = (np.concatenate([s[k] for s in items], 1) for k in ("first", "changed", "force"))
    clipped = np.concatenate([s["clipped"] for s in items])
    live = (hits[0] > 25) | (hits[0] == 0)
    check(hits.shape == (len(NAMES), len(clipped)), "Missing arm")
    success = (hits > 0).astype(int)
    models, pairs = {}, {}
    draws = np.random.default_rng(799221).integers(len(live), size=(10000, len(live)))
    for j, k in enumerate(NAMES):
        batches = [int(np.count_nonzero(s["first"][j])) for s in items]
        models[k] = dict(success=int(success[j].sum()), batches=batches,
                         over=int(success[j, live & clipped].sum()), inside=int(success[j, live & ~clipped].sum()),
                         by_step=[int(np.count_nonzero((hits[j] > 0) & (hits[j] <= i))) for i in range(25, 51, 5)])
        if j <= 1:
            continue
        d = success[1]-success[j]
        batch = [x-y for x, y in zip(models["ring"]["batches"], batches, strict=True)]
        pairs[k] = dict(saved=int((d > 0).sum()), lost=int((d < 0).sum()), net=int(d.sum()),
                        p=parent.exact(d.tolist()), batch_p=parent.exact(batch), batches=batch,
                        interval=np.quantile(d[draws].mean(1), [.025, .975]).tolist(),
                        changed=int(changed[j].sum()), force=int(force[j].sum()),
                        first=int((hits[1] != hits[j]).sum()))
    adj = parent.holm({k: v["p"] for k, v in pairs.items()})
    for k, v in pairs.items():
        v["holm"] = adj[k]
    return dict(n=len(live), replan=int(live.sum()), over=int((clipped & live).sum()), models=models,
                comparisons=pairs)


def main() -> None:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    args = run.base.live.study.options()
    root, cache = run.paths(args.pilot)
    cfg, nets = run.design(args.pilot, run.base.training.data.visual.setup())
    plans = signed(root/"submitted.json")
    check(cfg == read(root/"design.json") and plans["design"] == sha(root/"design.json")
          and plans["panels"].keys() == cfg["groups"].keys(), "Incomplete submissions")
    banks = {k: run.archive.state(net) for k, net in nets.items()}
    records, receipts = {}, {}
    env = ReacherDMControlWrapper(task="qpos_match", seed=0)
    try:
        env.reset(seed=0)
        parent.actuators(env)
        with h5py.File(run.base.native.DATA, "r", swmr=True) as data:
            for k, g in cfg["groups"].items():
                path = root/"plans"/(k+".json")
                checkup = root/"checks"/(k+".json")
                row = signed(path)
                check(row["design"] == plans["design"] and row["key"] == k and
                      plans["panels"][k] == sha(path), "Different control panel")
                ready = checkup.with_suffix(".verified.json") if args.verify else checkup
                if not (args.resume and ready.exists()):
                    raw, stamp = run.base.source(k, g)
                    check(row["source"] == stamp, "Wrong source history")
                    plan = run.archive.retrieve(cache/(k+".npz"), row["arrays"])
                    error = validate(raw, plan, row["observed"], banks, np.asarray(cfg["scale"]))
                    prev = reference(args.pilot, k, row)
                    observed = execute(env, data, g, raw, plan, prev, args.verify)
                    trace = run.archive.retain(cache/(k+"-execution.npz"), observed, args.verify)
                    run.seal(checkup, dict(plan=sha(path), peak=error, trace=trace,
                                           first=observed["first"].tolist()), args.verify)
                report = signed(checkup) if args.verify else read(checkup)
                records[k] = run.archive.retrieve(cache/(k+"-execution.npz"), report["trace"])
                check(report["plan"] == sha(path) and records[k]["first"].tolist() == report["first"],
                      "Stale receipt")
                receipts[k] = sha(checkup)
                print("Replayed Reacher feedback keys", k, flush=True)
    finally:
        env.close()
    panels = {k: summary([records[k]]) for k in cfg["groups"] if not k.isdigit()}
    if not args.pilot:
        panels["repeat"] = summary([records[str(j)] for j in range(10)])
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), checks=receipts, names=list(NAMES),
                                    panels=panels), args.verify)


if __name__ == "__main__":
    main()
