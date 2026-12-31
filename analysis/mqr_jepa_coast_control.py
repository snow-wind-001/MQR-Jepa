"""Verify native Reacher controls, delayed estimates and the paired full-denominator gate."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_coast_impulse import actuators, ticks
from analysis.mqr_jepa_directional_memory import exact
from analysis.mqr_jepa_hidden_velocity import branch
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_kernel_adjoint import independent_path
from analysis.mqr_jepa_predictor_confirmation import holm
from experiments import mqr_jepa_coast_control as run

sha, src, observer = run.sha, run.src, run.observer


def diagnostic(initial: tuple, points: np.ndarray, label: dict, i: int, shadow: np.ndarray,
               prediction: dict) -> dict:
    """Assess predictions against private diagnostics only after plans have been committed."""
    q = np.r_[initial[0][1], points[4:25:5, 1]]
    c = np.cos(q)
    lower, upper = sorted(c[[0, -1]])
    outside = max(c[1:-1].max()-upper, lower-c[1:-1].min(), 0.)
    m = label["inertia"][i]
    full = m @ label["velocity"][i]/.002
    residual = m @ (label["velocity"][i]-shadow)/.002
    gap = prediction["knots"][i, :, 1:5]-c[None, 1:5]
    check(np.all(np.isfinite(gap)), "Invalid pose readout")
    return dict(full=full.tolist(), residual=residual.tolist(),
                estimate=prediction["full"][i].tolist(), recent=prediction["recent"][i].tolist(),
                pose=(gap**2).mean(1).tolist(), initial=float(c[0]), final=float(c[-1]),
                valid=bool(prediction["valid"][i]), outside=float(outside),
                returned=bool(upper-lower <= .1 and outside > .1))


def changed(u: np.ndarray, stops: np.ndarray, hits: np.ndarray, native: np.ndarray,
            reference: int) -> dict:
    """Compare only valid commands, including the actual terminal request."""
    alive = np.arange(26, 51)[None] <= np.minimum(stops, stops[reference])[:, None]
    motion = np.any(u != u[reference], axis=-1) & alive
    actuator = np.clip(u, -1., 1.)
    force = np.any(actuator != actuator[reference], axis=-1) & alive
    check(not np.any(force & ~motion) and np.all(force.any(1) | ((hits == hits[reference])
          & (stops == stops[reference]) & (native == native[reference]))), "Hit without motor change")
    return dict(issued=np.packbits(motion.any(1)).tolist(), motors=np.packbits(force.any(1)).tolist())


def rebuild(item: tuple) -> tuple:
    (job, plans_at, book), folder, record, arms = item
    version, k, w, start, location, batch, origins = job[:7]
    key = f"{version}-{k}"
    obs = src.load(location/"visible"/k, batch["policy"])
    label = src.load(location/"evidence"/k, batch["evidence"])
    estimates = src.load(plans_at, book["arrays"])
    execution = src.load(folder/key, record["arrays"])
    index = np.flatnonzero(~label["hit"])
    lookup = {int(s):i for i, s in enumerate(index)}
    forecasts = estimates["plans"].reshape(len(index), len(arms)-1, 25, 2)
    policies = np.column_stack([obs["queue"][:, None], forecasts])
    check(book["weight"] == record["weight"] == w
          and book["origins"] == record["origins"] == digest(np.asarray(origins))
          and np.array_equal(obs["slots"], index) and book["slots"] == digest(index)
          and record["queues"] == digest(policies) and execution["mapping"].shape == policies.shape[:2],
          "Mismatched control arm or action")
    rows, seen = [], set()
    with h5py.File(src.SOURCE, "r", swmr=True) as f, run.prior.native.simulator("reacher") as env:
        env.reset(seed=11)
        actuators(env)
        for slot, (ep, t) in enumerate(origins):
            p = int(np.asarray(f["ep_offset"][ep]).item())+t
            seed = 11+slot
            first = obs["command"][slot]
            row = dict(slot=start+slot, weight=w, origin=[ep, t])
            rows.append(row)
            if slot not in lookup:
                win, track = independent_path(env, "reacher", f, p, first, seed)
                check(win and len(track) == label["stop"][slot] and
                      np.array_equal(track, label["path"][slot, :len(track)]), "Different early arrival")
                row.update(early=len(track), ticks=ticks(env, len(track), True), issued=digest(first[:len(track)]))
                continue
            i = lookup[slot]
            initial = f["qpos"][p], f["qvel"][p], f["qpos"][p+25]
            v5, _, _, _ = branch(env, "reacher", initial, seed, first, 20, np.zeros(2), 25)
            check(np.array_equal(v5, execution["shadow"][i]), "Incorrect five-request shadow")
            row["diagnostic"] = diagnostic(initial, label["path"][slot], label, i, v5, estimates)
            requests = policies[i]
            delta = np.linalg.norm(requests.astype(float)-requests[0], axis=-1)
            check(delta.max() < .120001 and not delta[:, 5:].any()
                  and (row["diagnostic"]["valid"] or not delta.any()), "Change outside eligible interval")
            ids = execution["mapping"][i]
            unique = {}
            for a, z in enumerate(ids):
                j = int(z)
                plan = requests[a]
                matches = unique.get(plan.tobytes())
                if matches is not None:
                    check(j == matches, "Unexpected duplicate dispatch")
                    continue
                check(j >= 0 and j not in seen, "Reused trajectory across different requests or slots")
                seen.add(j)
                unique[plan.tobytes()] = j
                sequence = np.vstack((first, plan))
                win, track = independent_path(env, "reacher", f, p, sequence, seed)
                stop = len(track)
                elapsed = ticks(env, stop, bool(win))
                points = execution["paths"][j]
                check(25 < stop <= 50 and (win or stop == 50)
                      and (win, stop, elapsed) == tuple(execution["events"][j])
                      and np.array_equal(track[:25], label["path"][slot])
                      and np.array_equal(track, points[:stop]) and not points[stop:].any(), "Physics divergence")
                if a == 0:
                    check(win == label["success"][i] and stop == label["finish"][i]
                          and np.array_equal(points, label["trajectory"][i]), "Reference control changed")
            hits, stops, native = execution["events"][ids].T
            row.update(hits=hits.tolist(), stops=stops.tolist(), ticks=native.tolist(),
                       changes={name:changed(requests, stops, hits, native, a) for a, name in enumerate(arms)
                                if not a or name.endswith("-ring")})
    check(seen == set(range(len(execution["events"]))) and len(seen) == len(execution["paths"]),
          "Extra or missing trajectory")
    return key, dict(rows=rows, replays=len(seen))


def matrices(rows: list, arms: list) -> tuple:
    n, k = len(rows), len(arms)
    hit = np.ones((n, k), bool)
    stop = np.zeros((n, k), np.int64)
    elapsed = np.zeros_like(stop)
    live = []
    for i, row in enumerate(rows):
        if "early" in row:
            stop[i], elapsed[i] = row["early"], row["ticks"]
            check(1 <= stop[i, 0] <= 25 and "diagnostic" not in row, "Invalid early hit")
        else:
            live.append(i)
            check(len(row["hits"]) == len(row["stops"]) == len(row["ticks"]) == k
                  and all(y in (0, 1) for y in row["hits"]), "Missing arm")
            hit[i], stop[i], elapsed[i] = row["hits"], row["stops"], row["ticks"]
            check((stop[i] > 25).all(), "Early crossover")
    check(np.all((stop <= 50) & ((stop == 50) | hit)) and np.all(elapsed <= 2*stop)
          and np.all(elapsed >= 2*stop-hit), "Invalid terminal event")
    return hit, stop, elapsed, np.asarray(live, np.int64)


def precision(samples: list, names: list, law: str) -> dict:
    if not samples:
        return dict(n=0)
    truth = np.asarray([s[law] for s in samples])
    s = np.asarray([v["estimate"] for v in samples])
    if law == "residual":
        s -= np.asarray([v["recent"] for v in samples])
    value = np.where(np.asarray([v["valid"] for v in samples])[:, None, None], s, 0.)
    pose = np.mean([v["pose"] for v in samples], axis=0)
    mse = np.square(value-truth[:, None]).mean(axis=(0, 2))
    baseline = float(np.square(truth).mean())
    check(np.isfinite(mse).all() and len(names) == len(mse), "Invalid error")
    return dict(n=len(samples), detected=sum(v["valid"] for v in samples), zero=baseline,
                methods={m:dict(mse=float(v), ratio=float(v/baseline) if baseline else None,
                                 posture=float(a)) for m, v, a in zip(names, mse, pose, strict=True)})


def compare(rows: list, spec: dict) -> tuple:
    arms = spec["arms"]
    names = list(observer.model.METHODS)
    weights = np.asarray([r["weight"] for r in rows])
    hit, stop, elapsed, live = matrices(rows, arms)
    ix = np.array([e["origin"] for e in rows])
    check(len(np.unique(ix[:, 0])) == len(rows) and [r["slot"] for r in rows] == list(range(len(rows))),
          "Nonunique development sources")
    samples = [rows[j]["diagnostic"] for j in live]
    counts = {}
    for a, label in enumerate(arms):
        diff = hit[:, a].astype(int)-hit[:, 0]
        counts[label] = dict(success=int(hit[:, a].sum()), gained=int((diff > 0).sum()),
                             lost=int((diff < 0).sum()), net=int(diff.sum()), final=int(sum(hit[:, a] & (stop[:, a] == 50))),
                             by_weight=[int(diff[weights == w].sum()) for w in TRAIN],
                             ticks=int((elapsed[:, a] != elapsed[:, 0]).sum()))
    tests, errors, columns, all_changes = {}, {}, {}, {}
    for ref in ["direct", *(law+"-ring" for law in spec["laws"])]:
        all_changes[ref] = {}
        for kind in ("issued", "motors"):
            bits = [np.unpackbits(np.asarray(rows[j]["changes"][ref][kind], np.uint8))[:len(arms)] for j in live]
            all_changes[ref][kind] = dict(zip(arms, np.asarray(bits).sum(0).tolist(), strict=True)) if bits else (
                dict.fromkeys(arms, 0))
    for law in spec["laws"]:
        tag = law+"-ring"
        base = arms.index(tag)
        errors[law] = {"all":precision(samples, names, law)}
        for category, flag in (("returning", True), ("remaining", False)):
            errors[law][category] = precision([x for x in samples if x["returned"] == flag], names, law)
        for a, name in enumerate(arms):
            if a == base or (a and not name.startswith(law+"-")):
                continue
            key = f"{tag}_minus_{name}"
            d = hit[:, base].astype(int)-hit[:, a]
            columns[key] = d
            gain, loss = int((d > 0).sum()), int((d < 0).sum())
            tests[key] = dict(net=gain-loss, gained=gain, lost=loss, p=exact(gain, loss),
                              per_weight=[int(d[weights == w].sum()) for w in TRAIN],
                              changed=all_changes[tag]["issued"][name], motors=all_changes[tag]["motors"][name])
    result = dict(n=len(rows), live=len(live), counts=counts, tests=tests, errors=errors, changes=all_changes)
    return result, columns, weights, ix

def intervals(columns: dict, weight: np.ndarray, seed: int, draws: int) -> dict:
    """Stratify by checkpoint with a shared draw across both versions and all comparisons."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(weight == w) for w in TRAIN]
    check(len(set(map(len, groups))) == 1 and sum(map(len, groups)) == len(weight)
          and len(weight) > 0, "Unbalanced checkpoints")
    values = np.column_stack(list(columns.values())).astype(float)
    out = []
    for start in range(0, draws, 200):
        m = min(draws-start, 200)
        samples = np.concatenate([rng.choice(g, size=(m, len(g))) for g in groups], 1)
        multiplicities = np.zeros((m, len(weight)))
        np.add.at(multiplicities, (np.arange(m)[:, None], samples), 1.)
        out.append(multiplicities @ values / len(weight))
    limits = np.quantile(np.concatenate(out), [.025, .975], axis=0).T
    return dict(zip(columns, limits.tolist(), strict=True))


def passage(results: dict, laws: list) -> dict:
    """Decide whether to spend untouched sources. Passing is not a significance claim."""
    outcomes = {}
    for law in laws:
        counts = [rep["counts"][law+"-ring"] for rep in results.values()]
        errors = [rep["errors"][law]["all"] for rep in results.values()]
        net = [c["net"] for c in counts]
        weights = np.sum([c["by_weight"] for c in counts], axis=0)
        accurate = [bool(s["n"] and s["methods"]["ring"]["mse"] < s["zero"]) for s in errors]
        outcomes[law] = dict(enabled=bool(min(net) > 0 and sum(weights > 0) >= 2 and all(accurate)),
                             nets=net, by_weight=weights.tolist(), beats_zero=accurate)
    choice = next((law for law in observer.model.LAWS if law in outcomes and outcomes[law]["enabled"]), None)
    return dict(decision=choice, criteria=outcomes)


def verify(args) -> None:
    folder, cache = run.paths(args.pilot)
    spec = run.design(args.pilot)
    book = src.signed(folder/"submitted.json")
    check(read(folder/"design.json") == spec and book["design"] == sha(folder/"design.json"),
          "Different precommitted controls")
    jobs = run.cases(args.pilot)
    cells = run.mapped(args, rebuild, [(item, cache, book["cells"][item[1].name], spec["arms"]) for item in jobs])
    check(cells.keys() == book["cells"].keys(), "Different sample grid")
    results, contrasts, tests = {}, {}, {}
    weights, origins = None, None
    for v in run.impulse.VERSIONS:
        rows = [r for k, val in sorted(cells.items()) if k.startswith(v+"-") for r in val["rows"]]
        check(len(rows) == src.COUNT["pilot" if args.pilot else "dev"], "Wrong denominator")
        results[v], columns, w, ix = compare(rows, spec)
        if weights is not None:
            check(np.array_equal(weights, w) and np.array_equal(origins, ix), "Different Reacher samples")
        weights, origins = w, ix
        for k, values in columns.items():
            tests[v+"-"+k] = results[v]["tests"][k]
            contrasts[v+"-"+k] = values
    ci = intervals(contrasts, weights, spec["bootstrap_seed"], spec["draws"])
    probabilities = holm({name:s["p"] for name, s in tests.items()})
    for name, value in tests.items():
        value.update(interval=ci[name], holm=probabilities[name])
    check(spec == run.design(args.pilot) and book == src.signed(folder/"submitted.json"),
          "Changed physical inputs")
    gate = passage(results, spec["laws"]) if not args.pilot else {}
    summary = dict(versions=results, family=len(tests), decision=gate,
                   trajectories=sum(c["replays"] for c in cells.values()))
    src.seal(folder/"effects.json", dict(source=sha(folder/"submitted.json"), summary=summary, cells=cells),
             args.verify)
    print("Verified committed controls", len(cells))


if __name__ == "__main__":
    verify(run.impulse.diagnostics.options())
