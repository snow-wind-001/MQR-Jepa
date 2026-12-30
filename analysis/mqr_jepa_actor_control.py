"""Replay completed second plans against PushT physics, including every early success."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, check_cell, digest, executed, paired, read
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from experiments import mqr_jepa_actor_control as plans
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc

OUTPUT = frames.OUT/"actor_control.json"


def evaluate(item: tuple) -> dict:
    """Execute precommitted plans with matched resets. No outcomes return to the planner."""
    initial, seed, prefix, actions, expected, steps, arms, earliest = item
    baseline = actions[0]
    check(arms[0] == "frozen" and actions.shape == (len(arms), 25, 2), "Bad plan envelope")
    result = {}
    for name, commands in zip(arms, actions, strict=True):
        success, stop = simulate(initial, seed, prefix, commands)
        if name == "frozen":
            check((expected, steps) == (success, stop), "Different Direct stop or success")
        common = min(steps, stop)-25
        diff = np.flatnonzero((commands[:common] != baseline[:common]).any(axis=1))
        if len(diff):
            check(26+diff[0] >= earliest, "Action changed before the promised intervention")
        else:
            check((expected, steps) == (success, stop), "New outcome without an issued change")
        result[name] = dict(success=success, stop=stop, first_change=int(26+diff[0]) if len(diff) else None,
                            plan=digest(commands), executed=digest(commands[:stop-25]))
    return result


def compare(rows: list[dict], names: tuple[str, ...], base: str = "frozen") -> dict:
    """Aggregate complete matched sources at each weight, with paired source resampling."""
    weights = sorted({r["weight"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    check(len(rows) == len(sources)*len(weights) ==
          len({(r["source"], r["weight"]) for r in rows}), "Incomplete source replication")
    ordered = sorted(rows, key=lambda r: (r["weight"], r["source"]))
    check(len({(r["source"], r["start"]) for r in rows}) == len(sources), "Inconsistent starts")
    values = np.asarray([[int(r["results"][m]["success"]) if r["steps"] > 25 else int(r["direct"])
                          for m in names] for r in ordered])
    ref = names.index(base)
    live = np.asarray([r["steps"] > 30 for r in ordered])
    diff = values-values[:, ref:ref+1]
    matrix = diff.reshape(len(weights), len(sources), len(names))
    signs = np.asarray(list(product((-1, 1), repeat=len(weights))))
    weight_net = matrix.sum(1)
    p = (np.abs(signs @ weight_net) >= np.abs(weight_net.sum(0))).mean(0)
    rng = np.random.default_rng(54251)
    samples = []
    for _ in range(40):
        counts = rng.multinomial(len(sources), [1./len(sources)]*len(sources), size=250)
        samples.append(counts @ matrix.sum(0)/len(ordered))
    bounds = np.quantile(np.vstack(samples), [.025, .975], axis=0)
    methods = {}
    for j, name in enumerate(names):
        d = diff[:, j]
        methods[name] = dict(successes=int(values[:, j].sum()), rescued=int((d == 1).sum()),
                             harmed=int((d == -1).sum()), delta=float(d.mean()), p=float(p[j]),
                             source_interval=bounds[:, j].tolist(), weight_changes=weight_net[:, j].tolist(),
                             success_after_t30=int(values[live, j].sum()),
                             changed_vs_direct=sum(r["steps"] > 25 and
                                                   r["results"][name]["first_change"] is not None for r in ordered))
    return dict(n=len(ordered), sources=len(sources), weights=weights, reference=base,
                replanned=sum(r["steps"] > 25 for r in ordered), direct_live_t30=int(live.sum()), methods=methods)


def report(workers: int) -> dict:
    receipt = read(plans.OUTPUT)
    check(receipt["code"] == plans.versions() and receipt["arms"] == list(plans.ARMS)
          and len(receipt["panels"]) == 36, "Unverified controller")
    orig = read(enc.FRAMES)
    check(orig["inputs"] == frames.groups(), "Changed historical inputs")
    rows, provenance = [], {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for key, record in sorted(receipt["panels"].items()):
            table = plans.load(key, record["arrays"])
            folder = frames.DEV/frames.PANELS[record["panel"]][0]
            ref, identity = (read(folder/f"{key}-{m}.json") for m in ("direct", "identity"))
            check_cell(ref)
            check_cell(identity)
            paired(ref, identity)
            check(record["weight"] == ref["train_seed"] and record["draw"] == ref["eval_seed"]
                  and table["slots"].tolist() == ref["trace"]["solver_calls"][1]["slots"]
                  and digest(table["commands"][0]) == ref["trace"]["solver_calls"][1]["plan_sha256"],
                  "Different original solve")
            check(ref["split"] == "dev" and ref["task"] == "pusht" and ref["actuator"] == "nominal",
                  "Non-development cell")
            sent, initial = executed(ref), initial_states(ref, enc.HOME)
            records, payloads = [], []
            for i, (source, step) in enumerate(ref["starts"]):
                success = bool(ref["episode_successes"][i])
                length = ref["trace"]["live_steps"][i]
                records.append(dict(source=source, start=step, direct=success, slot=i, steps=length,
                                    weight=record["weight"], draw=record["draw"], panel=record["panel"]))
                if length <= 25:
                    check(success, "Unexplained early stop")
                    continue
                j = len(payloads)
                actions = table["physical"][:, j]
                check(i == table["slots"][j] and np.array_equal(sent[25:length, i], actions[0, :length-25])
                      and (actions[:, :5] == actions[0, :5]).all(), "Changed nominal or common prefix")
                payloads.append((initial[i], record["draw"]+i, sent[:25, i], actions, success, length,
                                 plans.ARMS, 31))
            check(len(records) == 100 and len(payloads) == record["replanned"], "Lost an origin")
            for slot, result in zip(table["slots"], pool.map(evaluate, payloads), strict=True):
                records[slot]["results"] = result
            rows.extend(records)
            provenance[key] = dict(direct=orig["inputs"][key]["direct"], commands=record["arrays"]["physical"])
            print("Replayed", key, len(payloads), flush=True)
    summary = {}
    for s in ("validation", "replication"):
        group = [r for r in rows if r["panel"] == s]
        check(len(group) == 1800 and {r["weight"] for r in group} == set(TRAIN), "Missing weight")
        summary[s] = {base: compare(group, plans.ARMS, base) for base in ("frozen", "joint_ring")}
    return dict(scope="retrospective_physics_forks", code=e1.sha256_file(Path(__file__)),
                runner=e1.sha256_file(ROOT/"analysis/mqr_jepa_intact_recovery.py"),
                parent=e1.sha256_file(plans.OUTPUT), cells=provenance, rows=rows, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    check(1 <= args.workers <= 12, "Choose 1 to 12 simulation workers")
    results = report(args.workers)
    frames.save(OUTPUT, results, args.verify)
    print("Checked", len(results["rows"]))
