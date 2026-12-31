"""Score precommitted learned impulse revisions at both native Reacher substeps."""
from __future__ import annotations

from math import comb
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_live as prior
from analysis import mqr_jepa_visual_port as independent
from analysis.mqr_jepa_coast_impulse import actuators, ticks
from analysis.mqr_jepa_coast_plans import independent_mass
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_lewm_pusht import exact
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_control as run

NAMES = run.NAMES+run.EXTRA
MAIN = NAMES.index("ring")
KEEP = ("first", "ticks", "impulse", "truth", "changed", "force", "outside", "clipped")


def validate(raw: dict, plans: dict, banks: dict, inputs: list, scale: np.ndarray) -> float:
    """Independent masking, ordinary motor recurrence and edited requests."""
    live = np.flatnonzero(raw["alive"][25])
    start = raw["0_path"][:, 1][live]
    measured = raw["1_path"][:, 1]
    before = raw["sent"].swapaxes(0, 1)[live, :25]
    p = raw["0_path"][:, 2:7][live]
    x = dict(start=start, measured=measured, prediction=p, commands=before)
    check(np.array_equal(live, plans["slots"]) and [digest(v) for v in x.values()] == inputs,
          "Invalid observation boundary")
    x = {k: v.astype(float) for k, v in x.items()}
    results = {"original": np.zeros((len(live), 2))}
    for k in (*run.vp.VARIANTS, "random"):
        results[k] = independent.prior(x, banks[k], k if k != "random" else "ring", "ring")["residual"]
    for k in run.vp.INTERVENTIONS:
        results[k] = independent.prior(x, banks["ring"], "ring", k)["residual"]
    results["opposite"] = -results["ring"]
    ref = np.stack([results[k] for k in run.NAMES])
    diff = float(np.abs(ref-plans["residual"]).max())
    check(diff < .0001, "Different learned state")
    u = raw["1_command"].copy().reshape(-1, 25, 2)
    u *= scale[1]
    u += scale[0]
    half = plans["residual"]
    shift = half/np.maximum(5., np.linalg.norm(half, axis=2, keepdims=True)/.12)
    target = np.repeat(u[None], len(run.NAMES), axis=0)
    target[:, :, :5] = u[None, :, :5].astype(float)-shift[:, :, None]
    check(np.max(abs(plans["queues"]-target)) <= 1.2e-7 and np.array_equal(plans["queues"][0], u)
          and np.all(plans["queues"][:, :, 5:] == u[None, :, 5:]) and
          all(np.array_equal(plans["queues"][run.NAMES.index(k)], u) for k in ("clear", "none")),
          "Changed queue or late revision")
    return diff


def integrate(env, init: tuple, seed: int, u: np.ndarray, substeps: bool) -> tuple:
    """First pass calls env.step. The second pass inspects both internal time steps."""
    position, velocity, goal = init
    env.reset(seed=seed)
    env.set_state(position, velocity)
    env.set_target_qpos(goal)
    phys = env.env.physics
    impulse = np.zeros(2)
    done, t = False, 0
    for t, a in enumerate(u, 1):
        if substeps:
            for _ in range(2):
                out = env.env.step(a.astype(env.action_spec_dtype))
                done = bool((np.abs(phys.data.qpos-goal) < .05).all())
                check(done == out.last() and np.array_equal(phys.data.actuator_force, a.clip(-1., 1.)),
                      "Motor force or first-hit convention changed")
                if done:
                    break
        else:
            _, _, done, truncated, _ = env.step(a.copy())
            check(not truncated, "Truncated native execution")
        if done:
            break
        if t == 25:
            impulse = independent_mass(phys) @ phys.data.qvel.copy()/.002
    check(done or t == 50, "No replan after stage one")
    return int(t if done else 0), ticks(env, t, done), impulse, phys.data.qpos.copy()


def execute(env, f, raw: dict, plans: dict, old: dict, ref: dict, group: dict, substeps: bool) -> dict:
    ids = plans["slots"]
    indices = [run.native.NAMES.index(k) for k in ("ring", "end")]
    check(np.array_equal(old["slots"], ids), "Different comparison population")
    secondary = [run.native.coast.model.METHODS.index(k) for k in ("ring", "end")]
    old_s = np.where(old["valid"][:, None, None], old["full"][:, secondary], 0.).transpose(1, 0, 2)
    queue = np.concatenate((plans["queues"], old["queues"][indices]))
    n, m = len(group["selection"]), len(NAMES)
    first = np.zeros((m, n), dtype=int)
    length = np.zeros_like(first)
    estimate = np.zeros((m, n, 2))
    truth = np.zeros((n, 2))
    end = np.zeros_like(estimate)
    estimate[:, ids] = np.concatenate((plans["residual"], old_s))
    outside = np.zeros_like(first)
    sent = np.zeros((m, n, 50, 2), np.float32)
    for i, (idx, e, pos) in enumerate(group["selection"]):
        check(idx == e*201+pos and 0 <= pos <= 175, "Invalid start")
        initial = f["qpos"][idx], f["qvel"][idx], f["qpos"][idx+25]
        slot = np.flatnonzero(ids == i)
        prior_u = raw["sent"][:25, i]
        distinct = {}
        for k in range(m):
            u = np.concatenate((prior_u, queue[k, slot[0]])) if len(slot) else prior_u
            payload = u.tobytes()
            if payload not in distinct:
                distinct[payload] = integrate(env, initial, group["seed"]+i, u, substeps)
            hit, count, target, pose = distinct[payload]
            if k == 0:
                truth[i] = target
            check(np.array_equal(target, truth[i]), "Different common prefix")
            first[k, i], length[k, i], end[k, i] = hit, count, pose
            active = u[:hit or 50]
            sent[k, i, :len(active)] = active
            outside[k, i] = int((np.abs(active) > 1.).any(1).sum())
    ref_ix = [0, *indices]
    check(np.array_equal(first[[0, -2, -1]], ref["hit"][ref_ix]), "Different previous controls")
    check(np.array_equal(np.flatnonzero((first[0] == 0) | (first[0] > 25)), ids), "Wrong second-stage condition")
    check(np.all(np.where(first <= 25, first, 0) == np.where(first[0] <= 25, first[0], 0)),
          "Early hit changed")
    duration = np.where(first, first, 50)
    active = np.arange(50) < np.minimum(duration, duration[MAIN])[:, :, None]
    changed = ((sent != sent[MAIN]).any(-1) & active).any(-1)
    actual = sent.clip(-1., 1.)
    force = ((actual != actual[MAIN]).any(-1) & active).any(-1)
    check(np.all(force <= changed) and np.all((first == first[MAIN]) | force), "Result without a physical change")
    return dict(first=first, ticks=length, impulse=estimate, truth=truth, outside=outside, end=end,
                changed=changed, force=force, sent=sent,
                clipped=(np.abs(sent[0, :, :25]) > 1.).any((1, 2)))


def panel(data: list[dict]) -> dict:
    """Marginal effects on all origins. Additional conditional metrics use the shared pre-fork subset."""
    t = {k: np.concatenate([v[k] for v in data], axis=0 if k in ("clipped", "truth") else 1)
         for k in KEEP}
    first, truth = t["first"], t["truth"]
    success = first > 0
    alive = ~success[0] | (first[0] > 25)
    n = first.shape[1]
    if not alive.any() or np.square(truth[alive]).sum() <= 0.:
        raise ValueError("No replan or no reference impulse")
    boot = np.random.default_rng(799221).integers(0, n, (10000, n))
    comparisons, stats = {}, {}
    for i, k in enumerate(NAMES):
        loss = np.square(t["impulse"][i]-truth)
        per = [int(np.count_nonzero(v["first"][i])) for v in data]
        groups = {}
        for group, mask in (("all", alive), ("over", alive & t["clipped"]), ("inside", alive & ~t["clipped"])):
            if mask.any():
                groups[group] = dict(n=int(mask.sum()), success=int(success[i, mask].sum()),
                                     mse=float(loss[mask].mean()),
                                     ratio=float(loss[mask].sum()/np.square(truth[mask]).sum()))
        stats[k] = dict(success=int(success[i].sum()), batches=per, groups=groups,
                        cumulative=[int(np.count_nonzero(success[i] & (first[i] <= j))) for j in range(25, 51, 5)],
                        outside=int(t["outside"][i].sum()), ticks=int(t["ticks"][i].sum()),
                        steps=int(np.where(first[i], first[i], 50).sum()))
        if i == MAIN:
            continue
        d = success[MAIN].astype(int)-success[i].astype(int)
        saved, lost = int((d > 0).sum()), int((d < 0).sum())
        m = saved+lost
        p = min(1., 2*sum(comb(m, j) for j in range(min(saved, lost)+1))/(1 << m))
        blocks = [int(np.count_nonzero(v["first"][MAIN]))-a for v, a in zip(data, per, strict=True)]
        comparisons[k] = dict(saved=saved, lost=lost, net=saved-lost, p=p, batches=blocks,
                              cluster_p=exact(blocks), interval=np.quantile(d[boot].mean(1), [.025, .975]).tolist(),
                              actions=int(t["changed"][i].sum()), force=int(t["force"][i].sum()))
    adj = holm({k: v["p"] for k, v in comparisons.items()})
    for k in comparisons:
        comparisons[k]["holm"] = adj[k]
    return dict(n=n, replan=int(alive.sum()), models=stats, comparisons=comparisons)


def main() -> None:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    args = run.live.study.options()
    gpu = run.training.data.visual.setup()
    root, cache = run.paths(args.pilot)
    cfg, src = read(root/"design.json"), signed(root/"submitted.json")
    models, ref = run.weights(args.pilot)
    check(run.design(args.pilot, gpu, ref) == cfg and src["design"] == sha(root/"design.json")
          and set(src["panels"]) == set(cfg["groups"]), "Invalid commitments")
    banks = {k: run.archive.state(net) for k, net in models.items()}
    settings = read(run.native.OUT/"public/design.json")["common"]
    env = ReacherDMControlWrapper(task="qpos_match", seed=0)
    checks, records = {}, {}
    try:
        env.reset(seed=0)
        actuators(env)
        with h5py.File(run.native.DATA, "r", swmr=True) as data:
            for key, group in cfg["groups"].items():
                path = root/"plans"/(key+".json")
                result = root/"checks"/(key+".json")
                ready = result.with_suffix(".verified.json") if args.verify else result
                row = signed(path)
                check(sha(path) == src["panels"][key] and row["design"] == src["design"]
                      and row["key"] == key and row["parent"] == sha(run.source_paths(key)[1]/"plans.json"),
                      "Different cached origin")
                if not (args.resume and ready.exists()):
                    raw, old, ref_out, gl = prior.previous(key, group, settings)
                    plans = run.archive.retrieve(cache/(key+".npz"), row["arrays"])
                    peak = validate(raw, plans, banks, row["inputs"], np.array(cfg["scale"]))
                    evidence = execute(env, data, raw, plans, old, ref_out, group, args.verify)
                    trace = run.archive.retain(cache/(key+"-execution.npz"), evidence, args.verify)
                    run.seal(result, dict(plan=sha(path), peak=peak, trace=trace, key=key,
                                         first=evidence["first"].tolist()), args.verify)
                item = signed(result) if args.verify else read(result)
                check(item["plan"] == sha(path) and item["key"] == key, "Missing arm")
                records[key] = run.archive.retrieve(cache/(key+"-execution.npz"), item["trace"])
                checks[key] = sha(result)
                print("Physically replayed Reacher corrections", key, flush=True)
    finally:
        env.close()
    if args.pilot:
        metrics = dict(pilot=panel([records["pilot"]]))
    else:
        metrics = {k: panel([records[k]]) for k in ("public", "dev")}
        metrics["repeat"] = panel([records[str(j)] for j in range(10)])
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), checks=checks, names=list(NAMES),
                                    panels=metrics), args.verify)


if __name__ == "__main__":
    main()
