"""Recover intervention amplitudes, re-query the original frozen model, then replay PushT."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_predictive_control as run

OUTPUT = run.frames.OUT/"predictive_control.json"
ARMS = ("frozen", "coupled", "detached", "actor_only", "predictor_only", "command",
        "dampen", "opposite", "late", "early", "full", "action_two", "action_matched", "swap",
        "sum", "single", "first", "post")
FACTORIAL = ("coupled", "detached", "actor_only", "predictor_only")
EARLIEST = {m: dict(frozen=51, late=46, early=26).get(m, 36) for m in ARMS}


def correction(name, w, goal, z, y, raw, old, stats, warm):
    """Recover undivided block sums, then test the actual encoded and decoded action."""
    estimate = np.zeros((len(raw), 5, 2))
    if warm and name != "frozen":
        for step in range((EARLIEST[name]-26)//5, 5):
            t = 5*step
            r = 5-step
            remaining = (goal-y[:, step])@w
            if name == "dampen":
                remaining.fill(0.)
            if name == "command":
                remaining = (goal-z)@w-old[:, :t].sum(1)
            estimate[:, step] = (remaining-r*raw[:, t:t+5].sum(1))/(5*r*r)
    if name == "opposite":
        estimate = -estimate
    limit = np.sqrt(stats[1]@stats[1]/2.)
    scale = np.maximum(1., np.linalg.norm(estimate, axis=2, keepdims=True)/limit)
    return estimate, estimate/scale, int((scale > 1.).sum())


@torch.inference_mode()
def network(model, row, data, a):
    """Use frozen model.predict directly with independently built aligned plan histories."""
    stats = row["calls"]
    check({k: len(t) for k, t in stats.items()} == dict(encoder=0, action_encoder=10,
          intent_actor=5, predictor=5), "Different recurrence budget")
    previous = torch.as_tensor(data["previous"][100:], device="cuda:0")
    z, goal = [torch.as_tensor(data[k][100:], device="cuda:0") for k in ("start", "goal")]
    context = model.predictor.pos_embedding.size(1)
    for i, arm in enumerate(ARMS[:-1]):
        issued, proposed, stored = [torch.as_tensor(a[k][i], device="cuda:0")
                                    for k in ("commands", "proposals", "path")]
        actor = proposed if arm in ("predictor_only", "detached") else issued
        world = proposed if arm in ("actor_only", "detached") else issued
        states = torch.cat([z[:, None], stored], 1)
        for k in range(5):
            u = (actor[:, k-1] if k else previous)
            g = model.goal_intent(states[:, k], goal, 5-k)
            p = model.intent_actor.action_mean(states[:, k], g, model.action_encoder(u[:, None])[:, 0])
            check(torch.equal(p, proposed[:, k]), "Unmatched actor "+arm)
            part = slice(max(0, k+1-context), k+1)
            h = model.action_encoder(world[:, part].contiguous())
            new = model.predict(states[:, part], h)[:, -1]
            check(torch.equal(new, stored[:, k]), f"Unmatched action-conditioned state {arm}/{k}")


def audit(key, meta, row, previous, initial, model):
    raw = run.prior.history.source(key, meta)
    ids, _ = run.prior.history.old.before(key, raw, meta)
    with np.load(run.enc.CACHE/(key+".npz"), allow_pickle=False) as f:
        raw["previous"] = f["previous"]
    check(run.digest(raw["previous"]) == meta["sha256"]["previous"], "Different history")
    a = run.load(key, row["arrays"])
    old = run.prior.load(key, previous["arrays"])
    weights = dict(zip(run.prior.ARMS, old["heads"], strict=True))
    warm = bool(row["batch"])
    if row["batch"] == 1:
        initial = weights["adaptive"].copy()
    if warm:
        weights["first"] = initial
    check(np.array_equal(ids, a["slots"]) and np.array_equal(a["commands"][0], raw["commands"][100:])
          and np.array_equal(a["path"][0], raw["path"][100:]), "Changed Direct solution")
    check(np.array_equal(a["physical"][-1], old["physical"][run.prior.ARMS.index("adaptive")]), "Wrong post arm")
    stats = np.array(meta["scaler"])
    commands = inverse_transform(a["commands"], stats)
    original = inverse_transform(a["proposals"], stats)
    check(np.array_equal(commands, a["physical"][:-1]), "Changed physical scaling")
    z, goal = [raw[k][100:].astype(float) for k in ("start", "goal")]
    checked = {}
    for i, name in enumerate(ARMS[:-1]):
        q = weights[name] if name in weights else weights["adaptive"]
        y = np.concatenate([z[:, None], a["path"][i, :, :-1]], 1)
        estimate, applied, clips = correction(name, q, goal, z, y, original[i].astype(float),
                                               commands[i].astype(float), stats, warm)
        expected = a["proposals"][i].astype(float)+(applied/stats[1])[:, :, None].repeat(5, axis=2).reshape(
            len(z), 5, 10)
        err = float(np.max(np.abs(expected-a["commands"][i])))
        delta = float(np.abs(estimate-a["change"][i]).max())
        check(delta < 1.e-9 and err < 1.e-6, "Unverified change "+name)
        target = expected.astype(np.float32)
        check(np.allclose(a["commands"][i], target, atol=1.e-7, rtol=1.e-7), "Wrong rounded action")
        checked[name] = dict(command_error=err, formula_error=delta, clipped=clips,
                             actor_changed=int((a["proposals"][i] != a["proposals"][0]).any((1, 2)).sum()),
                             forecast_changed=int((a["path"][i] != a["path"][0]).any((1, 2)).sum()))
    network(model, row, raw, a)
    for name in FACTORIAL:
        compare = ARMS.index(name)
        check(np.array_equal(commands[compare, :, :15], commands[1, :, :15]), "Different shared prefix")
    return checked, initial


def check_network():
    gpu = run.e1.bind_gpu()
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    receipt, prior, parent = map(read, (run.OUTPUT, run.prior.OUTPUT, run.past.OUTPUT))
    check(receipt["code"] == run.versions() and receipt["gpu"] == gpu and list(ARMS) == receipt["arms"],
          "Changed predictive experiment")
    inputs, _ = run.prior.history.old.regression.prior.inputs()
    out = {}
    with sdpa_kernel_context("math"):
        for w in run.TRAIN:
            checkpoint = run.e1.checkpoint(run.enc.HOME, "pusht", w)
            expected = run.e1.sha256_file(run.enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to("cuda:0")
            for group, weight, keys in run.prior.history.batches(inputs):
                if weight != w:
                    continue
                history, frozen = {}, None
                for index, key in enumerate(keys):
                    meta, row = inputs[key], receipt["panels"][key]
                    check((row["weight"], row["batch"], row["panel"], row["draw"]) ==
                          (weight, index, group, meta["draw"]) and meta["checkpoint"] == expected,
                          "Wrong archive input")
                    prev = prior["panels"][key]
                    proof = run.past.check_cell(key, meta, prev, history, index)
                    check(proof == parent["audit"][key], "Unreproduced prequential calibration")
                    out[key], frozen = audit(key, meta, row, prev, frozen, model)
                    print("Predictive replay", key, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(out) == len(receipt["panels"]) == 36, "Incomplete audit")
    return out


def effects(rows, checked):
    cells = read(run.OUTPUT)["panels"]
    parent = {(r["weight"], r["draw"], r["slot"]): r for r in read(run.past.OUTPUT)["rows"]}
    effects = {}
    for label in ("validation", "replication"):
        group = [r for r in rows if r["panel"] == label]
        keys = {(r["weight"], r["draw"]): k for k, r in cells.items() if r["panel"] == label}
        warm = [r for r in group if cells[keys[r["weight"], r["draw"]]]["batch"]]
        live = [r for r in warm if r["steps"] > 25]
        counts = Counter()
        for r in group:
            prev = parent[r["weight"], r["draw"], r["slot"]]
            check(r["steps"] == prev["steps"] and r["source"] == prev["source"] and
                  (r["steps"] <= 25 or prev["results"]["adaptive"] == r["results"]["post"]), "Changed post outcome")
            if r["steps"] <= 25:
                continue
            results = r["results"]
            same = [min(results[m]["stop"], 40) for m in FACTORIAL]
            check(len(set(same)) == 1 and len({results[m]["stop"] > 40 for m in FACTORIAL}) == 1,
                  "Uncaused effect before step 41")
            for other in ARMS:
                a, b = results["coupled"], results[other]
                counts[other] += int(a["executed"] != b["executed"])
                check(a["executed"] != b["executed"] or a["success"] == b["success"], "Uncaused effect")
        keys_warm = [k for k in keys.values() if cells[k]["batch"]]
        plans = {m: {v: sum(checked[k][m][v] for k in keys_warm)
                     for v in ("clipped", "actor_changed", "forecast_changed")} for m in ARMS[:-1]}
        effects[label] = dict(warm=len(warm), replan=len(live), direct_after_40=sum(r["steps"] > 40 for r in group),
                              direct_warm_after_40=sum(r["steps"] > 40 for r in warm),
                              shared_warm_after_40=sum(r["results"]["coupled"]["stop"] > 40 for r in live),
                              shared_after_40=sum(r["steps"] > 25 and r["results"]["coupled"]["stop"] > 40
                                                  for r in group),
                              changed_vs_coupled=dict(counts), plans=plans)
    return effects


def main(workers: int, verify: bool) -> None:
    checked = check_network()
    results = late.replay(run, EARLIEST, ("frozen", *FACTORIAL, "command", "post", "full", "action_two"), workers)
    results.update(checks=checked, effects=effects(results["rows"], checked),
                   script=run.e1.sha256_file(Path(__file__)), parent=run.e1.sha256_file(run.OUTPUT))
    run.frames.save(OUTPUT, results, verify)
    print("Verified predictive steering", len(results["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.workers, args.verify)
