"""Independent native verification and paired source-level inference for the marker comparison."""
from __future__ import annotations

from contextlib import nullcontext
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_table as table
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, read
from experiments import mqr_jepa_marker_panel as run

NAMES, sha = run.NAMES, run.sha


def exact(deltas: list[int]) -> float:
    """Two-sided independent cluster flips by integer subset-sum convolution."""
    check(all(isinstance(v, (int, np.integer)) for v in deltas), "Expected integer cluster totals")
    d = [int(v) for v in deltas if v]
    total, size = abs(sum(d)), sum(abs(v) for v in d)
    if not total:
        return 1.
    ways = [1]
    for x in d:
        n = abs(x)
        ways.extend([0]*n)
        for i in range(len(ways)-1, n-1, -1):
            ways[i] += ways[i-n]
    check(sum(ways) == 1 << len(d), "Incorrect sign enumeration")
    return sum(c for i, c in enumerate(ways) if abs(2*i-size) >= total) / (1 << len(d))


def inference(cells: dict, tasks: list, weights: list, draws: list) -> dict:
    """Keep the full weight × draw history of each within-task source together."""
    results = table.table(cells, tasks, weights, draws, list(NAMES))
    counts = {}
    for cell in cells.values():
        for i, (source, _) in enumerate(cell["starts"]):
            hit = np.asarray([cell["summary"][k]["hits"][i] for k in NAMES], dtype=np.int64)
            key = (cell["task"], source)
            counts.setdefault(key, np.zeros(len(NAMES), np.int64))[:] += hit[1]-hit
    matrix = np.stack(list(counts.values()))
    p = {}
    for j, name in enumerate(NAMES):
        if name == "ring":
            continue
        field = "ring_minus_"+name
        d = matrix[:, j]
        effect = results["macro"][field]
        check(d.sum() == effect["net"], "Wrong cluster membership")
        p[field] = exact(d.tolist())
        effect.update(clusters=len(d), nonzero=int(np.count_nonzero(d)), source_p=p[field])
    bound = 0.
    for i, k in enumerate(sorted(p, key=p.get)):
        bound = min(1., max(bound, (len(p)-i)*p[k]))
        results["macro"][k]["source_holm"] = bound
    for task in tasks:
        entries = [v for v in cells.values() if v["task"] == task]
        for name in NAMES:
            arm = results["tasks"][task]["arms"][name]
            summaries = [x["summary"][name] for x in entries]
            arm["eligible"] = sum(s["eligible"] for s in summaries)
            arm["prefix_steps"] = sum(min(t, 25) for s in summaries for t in s["stops"])
            arm["suffix_steps"] = arm["steps"] - arm["prefix_steps"]
            if "dose" in summaries[0]:
                records = [s["dose"] for s in summaries]
                arm["dose"] = {k: sum(r[k] for r in records) for k in records[0]}
    return results


def independently_check(log: list, data: dict, slots: np.ndarray, starts: list, scale: np.ndarray,
                        observed: list, archive) -> float:
    """Restore inputs from the original archive and the simulator. Recompute all twelve alternatives."""
    from analysis import mqr_jepa_marker_live as audit
    source, native, calc = audit.source, audit.native, audit.math_check
    x, g = (native.images(archive, starts, t) for t in (0, 25))
    hist = native.history(archive, starts, scale.shape[1])
    check(log[0]["images"] == dict(pixels=digest(x), goal=digest(g)) and log[0]["history"] == digest(hist),
          "Wrong initial views or history")
    if not len(slots):
        check(not observed and len(log) == 1 and not data, "Unexpected second solve")
        return 0.
    y = np.stack(observed)
    check(log[1]["images"] == dict(pixels=digest(y), goal=digest(g[slots])), "Wrong live RGB")
    def pair(field):
        a, b = (source.unpack_array(v[field]) for v in log)
        return np.stack((a[slots], b), 1)
    seen = pair("seen")
    v = audit.policy.inputs.Inputs(seen[:, :, 0], seen[:, :, 1], seen[:, :, 2:], pair("nominal"),
                                   np.stack((x[slots], g[slots], y), 1))
    u = np.stack([native.inverse(v.actions[:, i], scale) for i in (0, 1)], 1)
    primary = audit.run.read_adjustment(log[1]["update"], len(slots), scale.shape[1])
    check(all(digest(t.numpy()) == digest(data[k][:, 0]) for k, t in primary._asdict().items())
          and digest(data["nominal"]) == digest(u[:, 1]), "Primary and submitted commands differ")
    peak = calc.verify(v, hist[slots, -1], scale, data)
    points = calc.markers(v.pixels)
    for j, kind in enumerate(NAMES[1:]):
        weights = calc.shape(v, kind)
        raw = [calc.decision(p, h, a, b, np.linalg.norm(scale[1, :2])/np.sqrt(2.), kind)
               for p, h, a, b in zip(points, hist[slots, -1], u, weights, strict=True)]
        check(digest(np.stack([r[0] for r in raw])) == digest(data["command"][:, j])
              and digest(np.asarray([r[1] for r in raw], dtype=bool)) == digest(data["eligible"][:, j]),
              "Different control bytes "+kind)
    return peak


def summarize(hits: np.ndarray, stop: np.ndarray, plans: np.ndarray, eligible: np.ndarray) -> dict:
    """Compare only the shared execution prefix. Include step-50 misses and exact step-25 hits."""
    check(hits.shape == stop.shape == eligible.shape == (100, len(NAMES))
          and plans.shape[:3] == (100, len(NAMES), 25) and plans.dtype == np.float32
          and np.all(hits | (stop == 50)) and np.all((stop > 0) & (stop <= 50))
          and np.all(np.minimum(stop, 26) == np.minimum(stop[:, :1], 26)), "Changed stopping panel")
    def compare(j, ref):
        common = np.arange(26, 51) <= np.minimum(stop[:, j], stop[:, ref])[:, None]
        change = np.any(plans[:, j] != plans[:, ref], axis=2)
        sent = np.any(change & common, axis=1)
        check(np.all(sent | ((hits[:, j] == hits[:, ref]) & (stop[:, j] == stop[:, ref]))),
              "Unexplained hit or stopping change")
        norm = np.linalg.norm(plans[:, j].astype(float)-plans[:, ref], axis=2)
        return dict(issued=int(sent.sum()), above=int(np.any((norm > 1.e-6) & common, axis=1).sum()),
                    plan=int(change.any(1).sum()))
    return {name: dict(hits=hits[:, j].tolist(), stops=stop[:, j].tolist(), count=int(hits[:, j].sum()),
                       eligible=int(eligible[:, j].sum()), vs_direct=compare(j, 0), ring_minus=compare(j, 1))
            for j, name in enumerate(NAMES)}


def shifts(plans: np.ndarray, slots: np.ndarray, data: dict, scale: np.ndarray,
           hits: np.ndarray, eligible: np.ndarray) -> dict:
    """Boundary-weighted total change of the entire FIFO, excluding downstream actuator clipping."""
    from analysis.mqr_jepa_marker_control import dose
    live = np.zeros(len(plans), bool)
    live[slots] = True
    limit = float(np.sqrt(np.mean(scale[1, :2]**2)))
    details = dose(plans, live, data.get("uncapped", np.empty((0, len(NAMES)-1, 25, 2))), limit)
    record = {}
    for j, label in enumerate(NAMES):
        active = eligible[:, 1] & (eligible[:, j] if j else live)
        off_limit = active & ~details["capped"][:, 1] & ~details["capped"][:, j]
        delta = hits[:, 1].astype(int)-hits[:, j].astype(int)
        group = dict(both=int(active.sum()), clear=int(off_limit.sum()),
                     saved=int((delta[off_limit] > 0).sum()), lost=int((delta[off_limit] < 0).sum()))
        for field in ("dose_before", "dose_after"):
            x = details[field]
            group[field+"_gap_sum"] = float(np.linalg.norm(x[active, 1]-x[active, j], axis=1).sum())
        record[label] = group
    return record


def cell(env, archive, base: dict, identity: dict, row: dict, data: dict, branches: dict) -> dict:
    from analysis import mqr_jepa_marker_live as audit
    audit.same_action(row, base)
    slots, commands = run.aligned(row, base, identity, data)
    task, draw, starts, trace = (row[k] for k in ("task", "eval_seed", "starts", "trace"))
    prefix, old = executed(row), executed(base)
    check(branches.keys() == {str(i) for i in slots}, "Wrong continuation records")
    n = (100, len(NAMES))
    hits, stop = np.zeros(n, bool), np.zeros(n, int)
    eligible = np.zeros(n, bool)
    plans = np.zeros((*n, 25, prefix.shape[2]), np.float32)
    observed = []
    if len(slots):
        plans[slots] = commands
        eligible[slots, 1:] = data["eligible"]
    check(not np.any((plans != plans[:, :1]).any((2, 3)) & ~eligible), "Unapproved change")
    peak = 0.
    for i, start in enumerate(starts):
        def execute(actions):
            return audit.native.independent(env, task, archive, start, i, draw, actions)
        live = base["trace"]["live_steps"][i] > 25
        path0 = None
        if live:
            ok, path0 = execute(old[:25, i])
            check(not ok and len(path0) == 25, "Unexpected first hit")
            observed.append(env.render().copy())
        group = branches.get(str(i))
        owner = [0]*len(NAMES)
        if live:
            owner = [next(k for k in range(j+1) if digest(plans[i, k]) == digest(q))
                     for j, q in enumerate(plans[i])]
            expected = {NAMES[j] for j, tag in enumerate(owner) if j == tag and j >= 2}
            check(group["owner"] == owner and set(group["states"]) == expected, "Invalid reuse or extra path")
        paths = {}
        for j, name in enumerate(NAMES):
            leader = owner[j] if live else 0
            if leader == j:
                u = np.concatenate((old[:25, i], plans[i, j])) if live else old[:base["trace"]["live_steps"][i], i]
                hit, path = execute(u)
                check((hit or len(path) == 50) and (not live or
                      (len(path) > 25 and audit.fork.same_path(path0, path[:25], task))), "Changed prefix")
                if j >= 2:
                    original = group["states"][name]
                    check(hit == original["hit"] and digest(u[:len(path)]) == original["sent"]
                          and audit.fork.same_path(path, np.asarray(original["path"]), task),
                          "Independent continuation changed")
                paths[j] = hit, path
            hit, path = paths[leader]
            if j < 2:
                reference = (base, row)[j]
                check(hit == reference["episode_successes"][i] and len(path) == reference["trace"]["live_steps"][i],
                      "World hit or duration changed")
                if j:
                    world = np.asarray(row["physical"][i]["after"])
                    check(audit.fork.same_path(world, path, task), "World trajectory changed")
                    peak = max(peak, float(np.abs(world-path).max()))
            hits[i, j], stop[i, j] = hit, len(path)
    err = independently_check(trace["updates"], data, slots, starts, np.asarray(row["scale"]), observed, archive)
    report = summarize(hits, stop, plans, eligible)
    for k, dose in shifts(plans, slots, data, np.asarray(row["scale"]), hits, eligible).items():
        report[k]["dose"] = dose
    return dict(starts=starts, task=task, replanned=len(slots), path_gap=peak, formula_gap=err, summary=report)

def receipts(folder: Path, task: str, spec: dict, lock: str) -> dict:
    wanted = {f"{task}-s{w}-e{d}" for w, d in product(spec["weights"], spec["draws"])}
    stamps = {}
    for phase, attempt in product(("world", "branch"), (1, 2)):
        label = f"{phase}{attempt}"
        file = folder / f"{label}-{task}.json"
        record = read(file)
        check(set(record["cells"]) == wanted and record["selection"] == lock
              and record["phase"] == phase and record["attempt"] == attempt
              and all(sha(folder / label / (k+".json")) == h for k, h in record["cells"].items()),
              "Unexpected or changed task cells")
        stamps[label] = sha(file)
    return stamps


def verify_task(args, folder: Path, cache: Path, spec: dict) -> None:
    from analysis import mqr_jepa_marker_live as audit
    import h5py
    import hdf5plugin  # noqa: F401
    parent, policy = audit.source, audit.policy
    task, lock = args.task, args.selection
    check(task in spec["tasks"], "Unexpected task")
    origin = receipts(folder, task, spec, lock)
    entries = {}
    with h5py.File(parent.clips.HOME / "datasets" / (TASKS[task]+".h5"), "r", swmr=True) as archive, \
            parent.prior.simulator(task) as env, (policy.sim.paired(env) if task == "cube" else nullcontext()):
        for w, d in product(spec["weights"], spec["draws"]):
            key = parent.kernel.name(task, w, d)
            base, identity = parent.references(spec, task, w, d, archive, bool(args.pilot))[:2]
            row, data = run.completed(folder, cache, task, key, lock)
            a, b = (parent.record(folder, lock, "branch", i, task, key) for i in (1, 2))
            check(run.compare(a["branches"], b["branches"], task) == b["peak"], "Changing replay errors")
            inputs = parent.fork.view(task, archive, row["starts"])
            entries[key] = cell(env, inputs, base, identity, row, data, a["branches"])
            print("Rebuilt marker trajectories", key, flush=True)
    check(spec == run.prepare(args)[2] and receipts(folder, task, spec, lock) == origin, "Study changed")
    policy.sim.write(folder / ("audit-"+task+".json"),
                     dict(selection=lock, receipts=origin, cells=entries), args.verify)
    print("Verified task marker responses", task, len(entries), flush=True)


def aggregate(args, folder: Path, spec: dict) -> None:
    from experiments import mqr_jepa_marker_response as policy
    from experiments import mqr_jepa_temporal_world as parent
    check(not args.pilot, "Never pool a pilot")
    cells, sources = {}, {}
    for task in spec["tasks"]:
        path = folder / ("audit-"+task+".json")
        verified = run.gate.verified(path)
        check(verified["selection"] == args.selection
              and verified["receipts"] == receipts(folder, task, spec, args.selection)
              and all(v["task"] == task for v in verified["cells"].values()), "Missing final task audit")
        sources[task] = sha(path)
        cells.update(verified["cells"])
    parent.panel.verify_assets(parent.clips.HOME, spec["tasks"])
    table_ = inference(cells, spec["tasks"], spec["weights"], spec["draws"])
    check(spec == run.prepare(args)[2], "Study changed during verification")
    policy.sim.write(folder / "outcomes.json", dict(selection=args.selection, sources=sources,
                     **table_), args.verify)
    print("Verified marker E1 panel", args.backend, len(cells), flush=True)


if __name__ == "__main__":
    args = run.options(audit=True)
    folder, cache, spec = run.prepare(args)
    if args.task == "all":
        aggregate(args, folder, spec)
    else:
        verify_task(args, folder, cache, spec)
