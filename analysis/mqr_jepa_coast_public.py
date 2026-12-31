"""Independently solve the two-axis observer and validate public first-hit control."""
from __future__ import annotations

from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_second_panel as stats
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from experiments import mqr_jepa_coast_public as run

NAMES, VERSIONS = run.NAMES, run.VERSIONS
sha, signed = run.sha, run.signed


def match_world(record: dict, slot: int, plan: np.ndarray, goal: np.ndarray,
                stop: int, hit: bool, details: dict) -> None:
    """Check both internal steps, including a success on the first substep."""
    check(record["slot"] == slot and np.array_equal(goal, record["target"])
          and np.array_equal(details["position"], record["after"])
          and stop == len(record["internal"]) == len(details["position"]) <= len(plan),
          "Different World goal, path or length")
    for i, frame in enumerate(record["internal"]):
        check(len(frame) == details["inner"][i] and np.array_equal(frame[-1]["q"], record["after"][i]),
              "Substep count or coordinates differ")
        for j, point in enumerate(frame):
            satisfied = bool((abs(np.asarray(point["q"])-goal) < .05).all())
            check(satisfied == point["last"] == (hit and i+1 == stop and j+1 == len(frame)),
                  "Missed internal first hit")


def physical(env, f, case: run.Case, row: dict, commands: np.ndarray, table: dict) -> dict:
    sent = executed(row)
    plans = np.zeros((100, len(NAMES), 50, 2), np.float32)
    plans[:, :, :25] = case.first[:, None]
    plans[case.slots, :, 25:] = commands
    lookup = table["lookup"]
    check(lookup.shape == (100, len(NAMES)) and lookup.dtype == np.int32, "Unregistered replay size")
    r = 0
    for i, start in enumerate(case.base["starts"]):
        index = {}
        t0 = int(np.asarray(f["ep_offset"][start[0]]).item())+start[1]
        goal = np.asarray(f["qpos"][t0+25])
        for j, command in enumerate(plans[i]):
            stamp = digest(command)
            if stamp not in index:
                index[stamp] = r
                horizon = 50 if i in case.slots else 25
                hit, details = stats.independent(env, run.TASK, f, i, case.base["eval_seed"], start, command[:horizon])
                stop = len(details["inner"])
                check(stop == table["stop"][r] and hit == table["hit"][r]
                      and (hit or stop == 50) and (stop > 25) == (i in case.slots),
                      "Incorrect first hit or horizon")
                for a,b in (("inner","inner"), ("position","position"), ("applied","effective")):
                    check(np.array_equal(table[a][r,:stop], details[b]) and not table[a][r,stop:].any(),
                          "Independent trajectory mismatch")
                r += 1
            k = index[stamp]
            check(lookup[i,j] == k, "Shared unequal requests or unrelated origins")
            t = int(table["stop"][k])
            if j == 0:
                baseline = case.baseline
                check(t == baseline["stops"][i] and table["hit"][k] == baseline["hits"][i]
                      and digest(plans[i,j,:t]) == digest(baseline["sent"][i,:t])
                      and np.array_equal(baseline["positions"][i,:t], table["position"][k,:t]),
                      "Old Direct and new physical replay disagree")
            if j == 1:
                check(t == row["trace"]["live_steps"][i] and table["hit"][k] == row["episode_successes"][i]
                      and digest(plans[i,j,:t]) == digest(sent[:t,i]), "World and native command mismatch")
                # The primary is the first alternative, so its predecessor can only be Direct.
                check(k == r-1, "Missing live control")
                match_world(row["physical"][i], i, command, goal, t, bool(table["hit"][k]), details)
    check(r == len(table["stop"]), "Unexpected replay surplus")
    hit, stop = table["hit"][lookup], table["stop"][lookup]
    same = np.arange(50) < np.minimum(stop, stop[:, 1:2])[:, :, None]
    def changed(u):
        return (np.any(u != u[:, 1:2], axis=-1) & same).any(-1).tolist()
    return dict(starts=case.base["starts"], hit=hit.tolist(), stop=stop.tolist(), replays=r,
                issued=changed(plans), applied=changed(table["applied"][lookup]))


def run_stage(args, cache: Path, stages: dict) -> dict:
    data = {}
    audit = args.phase == "audit"
    with (nullcontext() if audit else run.prior.native.simulator(run.TASK)) as env:
        for f, item in run.entries(args):
            row = run.record(cache, item, stages["world"], args.version)
            values, q = run.recover(cache, item, row, stages["choices"])
            if audit:
                report = run.confirmation.audit.verify_estimate(
                    item.obs, item.rgb, values, stages["choices"][item.key]["inputs"])
                data[item.key] = dict(**report, commands=digest(q), fallback=int((~values["valid"]).sum()),
                                      storage=[z["storage"] for z in row["trace"]["updates"]])
            else:
                check(digest(q) == stages["audit"][item.key]["commands"], "Unaudited requests")
                table = run.src.load(cache / "execution" / item.key, stages["execution"][item.key])
                data[item.key] = physical(env, f, item, row, q, table)
            print("Independently checked", args.phase, item.key, flush=True)
    return data


def contrast(episodes: np.ndarray, hit: np.ndarray, weights: np.ndarray,
             issued: np.ndarray, applied: np.ndarray) -> dict:
    """One exact two-sided distribution per contrast. One draw stream for both releases."""
    n = len(episodes)
    shape = (n, len(NAMES))
    check(n > 0 and weights.shape == (n,) and all(a.shape == shape and a.dtype == bool
          for a in (hit, issued, applied)) and not (applied & ~issued).any()
          and not issued[:, 1].any(), "Invalid source or contrast table")
    delta = hit[:, 1:2].astype(int) - hit.astype(int)
    check(not np.any((delta != 0) & ~applied), "Changed success without any motor change")
    sums, widths = stats.clusters(episodes, delta)
    dist = stats.sample(np.random.default_rng(268279), sums, widths, 10000)
    output = {}
    for j,k in enumerate(NAMES):
        if k == "ring":
            continue
        z, cluster = delta[:,j], sums[:,j]
        output[k] = dict(net=int(z.sum()), rescued=int((z > 0).sum()), lost=int((z < 0).sum()),
                         weights=[int(z[weights == w].sum()) for w in np.unique(weights)],
                         rate=float(z.mean()), interval=np.quantile(dist[:,j], [.025, .975]).tolist(),
                         changed_sources=int(np.count_nonzero(cluster)), p=stats.exact(cluster.tolist()),
                         issued=int(issued[:,j].sum()), applied=int(applied[:,j].sum()))
    return output


def summarize(stages: dict, pilot: int) -> dict:
    keys = [run.study.kernel.name(run.TASK,w,d) for w,d in run.grid(pilot)]
    weights = np.repeat([w for w,_ in run.grid(pilot)], 100)
    origins = None
    reports = {}
    for version in VERSIONS:
        cells = stages[version]["controls"]
        def join(k):
            return np.concatenate([np.asarray(cells[name][k]) for name in keys], axis=0)
        starts, hit, stops = join("starts"), join("hit"), join("stop")
        n = len(starts)
        check(n == len(weights) and stops.shape == hit.shape == (n,len(NAMES))
              and ((stops >= 1) & (stops <= 50) & (hit | (stops == 50))).all()
              and np.all(np.minimum(stops, 26) == np.minimum(stops[:, :1], 26)),
              "Changed membership or terminal state")
        if origins is None:
            origins = starts
        check(np.array_equal(starts, origins), "Different source rows across releases")
        report = contrast(starts[:,0], hit, weights, join("issued"), join("applied"))
        counts = {k:int(h.sum()) for k,h in zip(NAMES, hit.T, strict=True)}
        audit = stages[version]["audit"]
        active = int((stops[:,0] > 25).sum())
        check(active == sum(a["n"] for a in audit.values()), "Missing replan")
        reports[version] = dict(comparisons=report, success=counts, active=active,
            last_hits=(hit & (stops == 50)).sum(0).tolist(),
            replays=sum(c["replays"] for c in cells.values()), fallback=sum(r["fallback"] for r in audit.values()),
            peak_error=max(max(v["gap"].values()) for v in audit.values()),
            energy_error=max(v["energy"] for v in audit.values()),
            storage_max=max(sum(x.values()) for v in audit.values() for x in v["storage"]))
    unique = len(np.unique(origins, axis=0))
    sources = len(np.unique(origins[:,0]))
    if not pilot:
        check(unique == 300 and sources == 294 and len(origins) == 900
              and np.array_equal(origins.reshape(3,300,2), np.tile(origins[:300][None], (3,1,1))),
              "Changed published source clustering")
    p = {(v,k):c["p"] for v,item in reports.items() for k,c in item["comparisons"].items()}
    pooled = stats.holm(p)
    for main in (True, False):
        family = stats.holm({key:v for key,v in p.items() if (key[1] == "direct") == main})
        check(len(family) == (2 if main else 24), "Missing comparisons")
        for (v,k), adjusted in family.items():
            reports[v]["comparisons"][k].update(holm=adjusted, pooled_holm=pooled[v,k])
    accepted = all(v["comparisons"]["direct"]["holm"] < .05 and v["comparisons"]["direct"]["net"] > 0
                   for v in reports.values())
    return dict(versions=reports, rows=len(origins), origins=unique, sources=sources,
                bootstrap_seed=268279, draws=10000, names=NAMES, primary=accepted if not pilot else None)


def aggregate(args) -> None:
    inputs, tables = {}, {}
    for version in VERSIONS:
        single = Namespace(version=version, pilot=args.pilot)
        folder = run.paths(single)[0]
        inputs[version], tables[version] = run.parents(folder, run.design(single), "aggregate")
    report = summarize(tables, args.pilot)
    path = run.paths(args)[0] / "effects.json"
    run.seal(path, dict(inputs=inputs, report=report), args.verify)
    print("Verified both releases and all observer alternatives", flush=True)


if __name__ == "__main__":
    run.pipeline(run.options(True), sys.modules[__name__])
