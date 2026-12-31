"""Physically execute the committed Reacher alternatives and pair by distinct video."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_live as check_live
from analysis import mqr_jepa_visual_control as ref
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_factors as run

NAMES = run.NAMES


def rebuild(obs: dict, bank: dict, state: np.ndarray, queue: np.ndarray, scale: np.ndarray) -> float:
    ids = obs["slots"]
    x = dict(start=obs["paths"][ids, 0], measured=obs["measured"], prediction=obs["paths"][ids, 1:],
             commands=obs["first"].swapaxes(0, 1)[ids])
    x = {k: v.astype(float) for k, v in x.items()}
    weights = {k: run.archive.state(net) for k, net in bank.items()}
    m = {"original": np.zeros((len(ids), 2))}
    for k in (*run.REFITS, "random"):
        m[k] = ref.independent.prior(x, weights[k], k if k != "random" else "ring", "ring")["residual"]
    for k in run.MASK:
        m[k] = ref.independent.prior(x, weights["ring"], "ring", k)["residual"]
    error = float(abs(np.stack([m[k] for k in NAMES])-state).max())
    nominal = obs["second"].copy().reshape(-1, 25, 2)
    nominal *= scale[1]
    nominal += scale[0]
    target = np.repeat(nominal[None], len(NAMES), 0)
    delta = state / np.maximum(5., np.linalg.norm(state, axis=2, keepdims=True)/.12)
    target[:, :, :5] = target[:, :, :5].astype(float)-delta[:, :, None]
    check(error < .0001 and np.max(np.abs(target-queue)) <= 1.2e-7 and np.array_equal(nominal, queue[0])
          and np.array_equal(nominal, queue[NAMES.index("clear")])
          and np.all(queue[:, :, 5:] == nominal[None, :, 5:]), "Different action correction")
    return error


def execute(env, data, obs: dict, group: dict, plans: np.ndarray, verify: bool) -> dict:
    """Run all distinct requests from the same start. Never deduplicate by success or identity."""
    seeds, n = len(plans), len(group["selection"])
    first = np.zeros((seeds, len(NAMES), n), int)
    ticks = np.zeros_like(first)
    sent = np.zeros((*first.shape, 50, 2), dtype="f")
    end = np.zeros((*first.shape, 2))
    survivors = obs["slots"]
    for i, (idx, e, t) in enumerate(group["selection"]):
        check(t in range(176) and idx == e*201+t and data["ep_offset"][e]+t == idx, "Incorrect reset index")
        initial = data["qpos"][idx], data["qvel"][idx], data["qpos"][idx+25]
        later = np.flatnonzero(survivors == i)
        prefix = obs["first"][:, i]
        issued = {}
        for s in range(seeds):
            for j in range(len(NAMES)):
                u = np.concatenate((prefix, plans[s, j, later[0]])) if len(later) else prefix
                payload = u.tobytes()
                if payload not in issued:
                    issued[payload] = ref.integrate(env, initial, group["seed"]+i, u, verify)
                hit, count, _, coords = issued[payload]
                first[s, j, i], ticks[s, j, i], end[s, j, i] = hit, count, coords
                sent[s, j, i, :hit or 50] = u[:hit or 50]
    check((first[:, 0] == first[0, 0]).all() and (first[:, NAMES.index("clear")] == first[0, 0]).all(),
          "Inconsistent nominal branch")
    check((np.where(first <= 25, first, 0) == np.where(first[0, 0] <= 25, first[0, 0], 0)).all(),
          "Early result changed")
    return dict(first=first, ticks=ticks, sent=sent, end=end)


def aggregate(data: list[dict]) -> dict:
    """The 3 planner redraws and 3 viewer fits share a single set of 50 source IDs."""
    f = np.stack([t["first"] for t in data])
    if f.ndim != 4 or f.shape[2] != len(NAMES) or not np.isin(f, np.arange(51)).all():
        raise ValueError("Expected [redraws,fits,arms,episodes] first hits")
    n = f.shape[-1]
    live = (f[:, :, 0] == 0) | (f[:, :, 0] > 25)
    check((live == live[:, :1]).all() and (f[:, :, 0] == f[:, :1, 0]).all(), "Invalid control pairing")
    m = NAMES.index("ring")
    hit = (f > 0).astype(int)
    d = hit[:, :, m:m+1]-hit
    boot = np.random.default_rng(931881).integers(n, size=(10000, n))
    result, tests = {}, {}
    for j, k in enumerate(NAMES):
        result[k] = dict(by_fit=hit[:, :, j].sum((0, 2)).tolist(), by_stream=hit[:, :, j].sum(-1).tolist(),
                         rate=float(hit[:, :, j].mean()))
        if j == m:
            continue
        x = d[:, :, j]
        totals = x.sum((0, 1))
        sample = x.mean((0, 1))[boot].mean(1)
        tests[k] = dict(p=ref.exact(totals.tolist()), source=totals.tolist(), delta=float(x.mean()),
                        saved=(x > 0).sum((0, 2)).tolist(), lost=(x < 0).sum((0, 2)).tolist(),
                        interval=np.quantile(sample, [.025, .975]).tolist())
    adj = ref.holm({k: v["p"] for k, v in tests.items()})
    for k in tests:
        tests[k]["holm"] = adj[k]
    return dict(sources=n, fits=f.shape[1], streams=f.shape[0], replan=live[:, 0].sum(-1).tolist(),
                models=result, comparisons=tests)


def compare(sent: np.ndarray, first: np.ndarray) -> dict:
    """Count changed common live requests and report their magnitude after actuator clipping."""
    main = NAMES.index("ring")
    n = np.where(first, first, 50)
    active = np.arange(50) < np.minimum(n, n[:, main:main+1])[..., None]
    force = sent.astype(float).clip(-1., 1.)
    delta = np.linalg.norm(force-force[:, main:main+1], axis=-1)
    peak = np.where(active, delta, 0.).max(-1)
    check(np.all((first == first[:, main:main+1]) | (peak > 0.)), "Unexplained outcome")
    return dict(changed=((sent != sent[:, main:main+1]).any(-1) & active).any(-1), force=peak)


def main() -> None:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    args = run.base.live.study.options()
    root, cache = run.paths(args.pilot)
    cfg, src = run.spec(args.pilot)
    sub = signed(root/"submitted.json")
    check(read(root/"design.json") == cfg and sub["design"] == sha(root/"design.json")
          and cfg["groups"].keys() == sub["batches"].keys(), "Unmatched action panels")
    parent, store = run.parent(args.pilot)
    official = signed(parent/"audit.json")
    check(official["submitted"] == cfg["source"], "Unverified live controls")
    nets = [run.weights(args.pilot, seed) for seed in cfg["seeds"]]
    env = ReacherDMControlWrapper(task="qpos_match", seed=0)
    rows, receipts = [], {}
    try:
        env.reset(seed=0)
        ref.actuators(env)
        with h5py.File(run.base.native.DATA, "r", swmr=True) as data:
            for key, group in cfg["groups"].items():
                obs = run.original(args.pilot, key, src)
                r = sub["batches"][key]
                check({k: digest(v) for k, v in obs.items()} == r["observed"], "Changed observations")
                plan = run.archive.retrieve(cache/(key+".npz"), r["arrays"])
                errors = [rebuild(obs, net, state, queue, np.asarray(cfg["scale"])) for net, state, queue in
                          zip(nets, plan["states"], plan["queues"], strict=True)]
                t = execute(env, data, obs, group, plan["queues"], args.verify)
                for name in ("original", "ring"):
                    label = key+"-"+name
                    recorded, _ = check_live.load(parent, store, src, label)
                    j = NAMES.index(name)
                    check(t["first"][0, j].tolist() == official["comparisons"][label]["first"]
                          and np.array_equal(t["sent"][0, j].swapaxes(0, 1)[:len(recorded["sent"])], recorded["sent"]),
                          "Different native execution")
                stamps = run.archive.retain(cache/(key+"-execution.npz"),
                            dict(**t, **compare(t["sent"], t["first"])), args.verify)
                rows.append(t)
                receipts[key] = dict(arrays=stamps, errors=errors, first=t["first"].tolist())
                print("Verified Reacher viewer fits", key, flush=True)
    finally:
        env.close()
    result = aggregate(rows)
    if not args.pilot:
        check(official["primary"] == check_live.primary(official["comparisons"], list(cfg["groups"]))
              and result["sources"] == 50 and result["fits"] == result["streams"] == 3,
              "Inconsistent primary comparison")
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), checks=receipts, **result), args.verify)


if __name__ == "__main__":
    main()
