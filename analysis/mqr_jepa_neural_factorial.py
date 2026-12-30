"""Disentangle source fitting, encoder content, prediction, and closed-loop execution."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments import mqr_jepa_neural_factorial as exp

HORIZONS = (1, 3, 5)
GROUPS = {"pusher_xy": (0, 1), "pusher_velocity": (2, 3), "object_xy": (4, 5),
          "object_velocity": (7, 8), "relative_xy": (19, 20), "goal_offset_xy": (21, 22)}


def windows(observation: np.ndarray, actions: np.ndarray, duration: np.ndarray,
            side: np.ndarray) -> dict:
    """All starts with live pre-action observations through t+5. No padded terminal state."""
    n, limit = observation.shape[:2]
    check(observation.shape == (n, limit, 23) and actions.shape == (n, limit, 2)
          and duration.shape == side.shape == (n,) and np.isin(side, [-1., 1.]).all()
          and np.all((duration >= 1) & (duration <= limit)), "Unexpected probe shapes")
    ep, t = np.nonzero(np.arange(limit)[None, :] + max(HORIZONS) < duration[:, None])
    check(len(ep) > 1, "Insufficient live motion")
    idx = t[:, None] + np.arange(6)
    obs = observation[ep[:, None], idx]
    act = actions[ep[:, None], idx[:, :5]]
    sign = torch.tensor(side[ep], dtype=torch.float32)
    body = exp.low.policy.mirror(torch.from_numpy(obs.reshape(-1, 23)), sign.repeat_interleave(6))
    motion = exp.low.policy.motor(torch.from_numpy(act.reshape(-1, 2)), sign.repeat_interleave(5))
    # Move a full longest episode along the flattened live windows. This is a
    # permutation, preserving every action block while forbidding self matches.
    shift = int(np.bincount(ep).max())
    perm = np.roll(np.arange(len(ep)), shift)
    check(not (ep == ep[perm]).any(), "Cannot separate mismatched source episodes")
    return dict(obs=body.reshape(-1, 6, 23), act=motion.reshape(-1, 5, 2),
                episode=ep, offset=t, permutation=perm)


def decoder(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal scale-relative ridge on centered source activations, no probe targets."""
    mx, my = x.mean(0), y.mean(0)
    a = x - mx
    gram = a.T @ a
    ridge = max(1.e-3*np.trace(gram) / len(gram), 1.e-12)
    w = np.linalg.solve(gram+ridge*np.eye(len(gram)), a.T @ (y-my))
    return w, my - mx @ w


def mse(diff: np.ndarray, active: np.ndarray) -> dict:
    """Error in source-standardized coordinates; low-variance axes excluded."""
    per = np.square(diff).mean(0)
    check(len(active) == len(per) == 23 and active.any(), "Expected active body coordinates")
    out = {"all": float(per[active].mean())}
    for k, ids in GROUPS.items():
        live = [i for i in ids if active[i]]
        out[k] = float(per[live].mean()) if live else None
    return out


@torch.no_grad()
def forecast(net, data: dict, probes: dict) -> dict:
    """Use a fresh source linear decoder to evaluate common factual multi-step windows."""
    train = data["current"]
    raw = train.double().numpy()
    active = raw.std(0) > .001
    mu, scale = raw.mean(0), raw.std(0).clip(min=.001)
    z = net.encode(train).double().numpy()
    w, bias = decoder(z, (raw-mu)/scale)
    b, a = probes["obs"], probes["act"]
    codes = net.encode(b.reshape(-1, 23)).reshape(len(b), 6, -1)
    current = codes[:, 0]
    present = current.double().numpy()
    content = (b.double().numpy()-mu) / scale
    out = {"source": spectrum(z), "probe": spectrum(present), "active": np.flatnonzero(active).tolist(),
           "content": mse(present @ w + bias - content[:, 0], active),
           "mean_only": mse(content[:, 0], active), "horizons": {}}
    for h in HORIZONS:
        target = codes[:, h].double().numpy()
        truth = content[:, h]
        change = float(np.square(target-present).mean())
        check(change > 1.e-14, "Vanishing latent displacement, do not interpret prediction ratios")
        out["horizons"][str(h)] = {
            "latent_displacement_mse": change, "true_code_decoder": mse(target @ w + bias - truth, active),
            "observed_persistence": mse(content[:, 0] - truth, active), "rollouts": {}}
    variants = {"executed": a, "zero": torch.zeros_like(a), "cross_episode": a[probes["permutation"]],
                "persistence": None}
    for key, moves in variants.items():
        hcode = current
        for t in range(5):
            if moves is not None:
                hcode = hcode + net.increment(hcode, moves[:, t])
            if t+1 not in HORIZONS:
                continue
            row = out["horizons"][str(t+1)]
            forecast_z = hcode.double().numpy()
            err = np.square(forecast_z-codes[:, t+1].double().numpy()).mean()
            err_body = mse(forecast_z @ w + bias - content[:, t+1], active)
            row["rollouts"][key] = dict(latent_mse=float(err), relative=float(err/row["latent_displacement_mse"]),
                                        decoded=err_body)
    return out


def record(seed: int) -> dict:
    info = exp.weights(seed)
    path = exp.OUT/f"source-{seed}.json"
    execution = read(path)
    original = read(exp.low.OUT/f"probe-{seed}.json")
    check(execution["seed"] == seed and execution["sources"] == exp.sources(seed)
          and execution["fit"] == sha256((exp.OUT/f"fit-{seed}.json").read_bytes()).hexdigest(),
          "Sources changed")
    check(len({v["schedule"] for v in info.values()}) == len({v["initial"] for v in info.values()}) == 1,
          "Unpaired training")
    arrays, _ = exp.low.starts.load(seed)
    source = exp.low.source_data(arrays)
    side = np.sign(arrays[exp.low.PROBE+".true_goal_xy"][:, 1])
    with np.load(exp.CACHE/f"factual-{seed}.npz", allow_pickle=False) as fp:
        prior = {k: fp[k] for k in fp}
    check({k: exp.low.starts.tape.array_digest(v) for k, v in prior.items()} == original["arms"]["jepa"]["digests"],
          "Factual windows not from the matched execution")
    probes = windows(prior["body"][:, 0], prior["actions"][:, 0], prior["duration"][:, 0], side)
    arms = execution["arms"]
    check(set(arms) == {c.key+"."+m for c in exp.CELLS.values() for m in c.deployments},
          "Missing intervention")
    for k, arm in arms.items():
        check(arm["hits"] == arm["bits"]["success"].count("1") and arm["walls"] == arm["bits"]["wall"].count("1")
              and arm["n"] == len(arm["duration"]) == len(arm["bits"]["success"]) == 240
              and all(len(s) == 240 and set(s) <= set("01") for s in arm["bits"].values())
              and sum(arm["duration"]) == arm["steps"] and min(arm["duration"]) > 0 and max(arm["duration"]) <= 75,
              "Invalid paired source execution")
    for key, ref in (("p1_d1_c1.both", "jepa"), ("p1_d1_c1.current", "no_error"),
                     ("p1_d1_c1.masked", "no_prediction"), ("p0_d0_c1.both", "bc")):
        check(arms[key]["digests"] == original["arms"][ref]["digests"], "Unreproduced original arm")
    fits = {k: forecast(exp.restore(seed, cell, info[k]), source, probes) for k, cell in exp.CELLS.items()}
    return {"windows": len(probes["episode"]), "eligible_episodes": len(np.unique(probes["episode"])),
            "source": sha256(path.read_bytes()).hexdigest(), "features": fits,
            "control": {k: {field: r[field] for field in ("hits", "walls", "changed_vs_primary")}
                        for k, r in arms.items()}}


def contrasts() -> dict[str, list[tuple[str, str]]]:
    """Predefined main effects and paired control contrasts."""
    groups = defaultdict(list)
    for x in product((1, 0), repeat=2):
        i, j = x
        groups["predictive"].append((f"p1_d{i}_c{j}.both", f"p0_d{i}_c{j}.both"))
        groups["detach"].append((f"p{i}_d1_c{j}.both", f"p{i}_d0_c{j}.both"))
        groups["content"].append((f"p{i}_d{j}_c1.both", f"p{i}_d{j}_c0.both"))
    for c in (0, 1):
        k = f"p1_d1_c{c}"
        groups["auxiliary_on_state"].append((f"state_p1_c{c}.masked", f"state_p0_c{c}.masked"))
        groups["feedback_vs_state"].append((k+".both", f"state_p1_c{c}.masked"))
        groups["feedback_vs_difference"].append((k+".both", f"difference_c{c}.difference"))
        groups["error_vs_difference"].append((f"history_c{c}.history", f"difference_c{c}.difference"))
        groups["trained_full_vs_current"].append((k+".both", f"current_c{c}.current"))
        groups["trained_full_vs_history"].append((k+".both", f"history_c{c}.history"))
        for mode in ("current", "history", "masked"):
            groups["withdrawal_"+mode].append((k+".both", k+"."+mode))
    return dict(groups)


def paired(rows: list[dict], pairs: list[tuple[str, str]]) -> dict:
    """Average within weights, then use one sign for all observations of the same seed."""
    check(len(rows) == 6 and pairs, "Six replicated seeds required")
    diff, rescued, harmed = [], 0, 0
    for arms in rows:
        per = 0
        for left, right in pairs:
            a, b = [np.array(list(arms[k]["bits"]["success"]), dtype=int) for k in (left, right)]
            rescued += int(np.sum(a > b))
            harmed += int(np.sum(a < b))
            per += int((a-b).sum())
        diff.append(per)
    flips = np.asarray(list(product((-1, 1), repeat=6)))
    check(sum(diff) == rescued-harmed, "Paired reconstruction failed")
    return dict(pairs=[list(v) for v in pairs], rescued=rescued, harmed=harmed, per_seed_net=diff,
                per_seed_denominator=240*len(pairs), mean=float(np.mean(diff)/len(pairs)/240),
                p_two=float(np.mean(np.abs(flips @ diff) >= abs(sum(diff)))))


def aggregate() -> dict:
    results = {str(seed): record(seed) for seed in exp.SEEDS}
    arms = [read(exp.OUT/f"source-{s}.json")["arms"] for s in exp.SEEDS]
    scores = {k: {field: sum(row[k][field] for row in arms) for field in ("hits", "walls", "changed_vs_primary")}
              for k in arms[0]}
    summary = {}
    for k in exp.CELLS:
        rows = [r["features"][k] for r in results.values()]
        metrics = {"effective_rank": lambda q: q["probe"]["rank"],
                   "centered_rms": lambda q: q["probe"]["centered_rms"],
                   "content": lambda q: q["content"]["all"]}
        summary[k] = {key: float(np.mean([fn(v) for v in rows])) for key, fn in metrics.items()}
        for horizon in ("1", "3", "5"):
            for mode in ("executed", "zero", "cross_episode", "persistence"):
                parts = [r["horizons"][horizon]["rollouts"][mode] for r in rows]
                summary[k][mode+"_h"+horizon] = {
                    "relative": float(np.mean([r["relative"] for r in parts])),
                    "decoded": float(np.mean([r["decoded"]["all"] for r in parts]))}
    effects = {k: paired(arms, v) for k, v in contrasts().items()}
    order = sorted(effects, key=lambda k: effects[k]["p_two"])
    adj = 0.
    for j, k in enumerate(order):
        adj = min(1., max(adj, (len(order)-j)*effects[k]["p_two"]))
        effects[k]["p_holm"] = adj
    return {"scope": "source_32_demonstrations_given_correct_side_development",
            "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "seeds": results,
            "means": summary, "scores": scores, "effects": effects}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--check-seed", type=int, choices=exp.SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.check_seed is not None:
        data = record(args.check_seed)
        print(data["windows"], data["eligible_episodes"], data["control"]["p1_d1_c1.both"])
    else:
        data = aggregate()
        exp.low.write(exp.OUT/"summary.json", data, args.verify)
        for key, r in data["effects"].items():
            print(key, r["per_seed_net"], r["mean"], r["p_two"], r["p_holm"])
