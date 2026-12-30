"""Check transfer of delayed prediction to control, including actual actuation changes."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_neural_delay import active, compare, tally
from analysis.mqr_jepa_delay_start import applied_change
from experiments import mqr_jepa_contact_memory as exp

MODES = exp.memory.MODES
LAGS = exp.LAGS
SCHEDULES = exp.SCHEDULES


def due(horizon: np.ndarray, duration: np.ndarray) -> np.ndarray:
    """Row-by-row maturity histogram independent of the executor's list of tickets."""
    check(horizon.ndim == 2 and len(duration) == len(horizon), "Missing horizons")
    out = np.zeros_like(horizon)
    for row, n in enumerate(duration):
        guess = horizon[row, :n]
        check(((guess >= 0) & (guess <= 5)).all(), "Unregistered forecast")
        index = np.arange(n)+guess
        used = (guess > 0) & (index <= n)
        out[row, :n] = np.bincount(index[used]-1, minlength=n)
    return out


def validate(d: dict, lag: int, schedule: str, calibrated: bool) -> dict:
    n = d["duration"]
    mask = active(n)
    check(np.all((n > 0) & (n <= exp.T)) and len(n) == 96 and
          not (d["success"] & d["wall"]).any() and np.all(d["success"] | d["wall"] | (n == exp.T))
          and all(np.isfinite(v).all() for v in d.values()), "Incorrect stopping")
    check(not d["actions"][~mask].any() and not d["applied"][~mask].any()
          and np.square(d["actions"]).sum(-1).max() < 1.00001, "Changed padding or commands")
    expected = np.zeros_like(d["actions"])
    expected[:, lag:] = d["actions"][:, :exp.T-lag]
    check(expected[mask].tobytes() == d["applied"][mask].tobytes(), "Wrong physical queue")
    states = np.arange(exp.T+1)[None] <= n[:, None]
    exp.low.policy.assert_neutral(d["states"][states])
    check(not d["states"][~states].any(), "State after terminal")
    horizon = d["estimate"]
    check(np.isin(horizon[mask], np.arange(6)).all() and np.all(horizon[~mask] == -1), "Invalid delay")
    if schedule == "warm":
        check(not ((horizon != np.minimum(np.arange(exp.T), lag)) & mask).any(), "Altered reference schedule")
    if calibrated:
        count = due(horizon, n)
        check(np.array_equal(d["matured"], count) and not (d["sse"] < 0.).any()
              and not d["sse"][count == 0].any(), "Incorrect mature target count or loss")
    return {"hits": int(d["success"].sum()), "walls": int(d["wall"].sum()),
            "contact": int(d["contact"].sum()), "n": len(n), "steps": int(mask.sum()),
            "matured": int(count.sum()) if calibrated else 0,
            "error_sum": float(d["sse"].sum(dtype=np.float64)) if calibrated else 0.,
            "lag_match": int((horizon[mask] == lag).sum())}


def load(seed: int, panel: str, lag: int, schedule: str, controls: dict) -> dict:
    tag = f"{seed}-{panel}-{lag}-{schedule}"
    path = exp.OUT/f"cell-{tag}.json"
    record = read(path)
    base = read(exp.baseline.OUT/f"cell-{seed}-{panel}-{lag}.json")
    check(record["label"] == panel and record["schedule"] == schedule and record["lag"] == lag and
          record["seed"] == seed and record["sources"] == exp.sources(seed) and
          record["starts"] == base["starts"] and record["sides"] == base["signs"] and
          record["weights"] == base["model"] == controls["model"] and
          record["priors"] == sha256((exp.OUT/f"source-{seed}.json").read_bytes()).hexdigest()
          and set(record["arms"]) == set(MODES), "Stale actor or configuration")
    raw, arms, costs = {}, {}, {}
    for name in MODES:
        cell = record["arms"][name]
        calibrated = name not in ("body", "jepa")
        if calibrated:
            file = exp.CACHE/f"{tag}-{name}.npz"
        else:
            old = schedule+"_"+name
            check(cell == base["arms"][old], "Changed paired controls")
            file = exp.baseline.CACHE/f"{seed}-{panel}-{lag}-{old}.npz"
        with np.load(file, allow_pickle=False) as reader:
            d = dict(reader)
        check({k: exp.DIGEST(v) for k, v in d.items()} == cell["sha256"], "Stale command trace")
        raw[name] = d
        arms[name] = validate(d, lag, schedule, calibrated)
        costs[name] = cell["cost"]
    comparisons = {}
    anchor = raw["ring"]
    for name, d in raw.items():
        check(np.array_equal(anchor["states"][:, 0], d["states"][:, 0]) and
              np.array_equal(anchor["actions"][:, 0], d["actions"][:, 0]), "Unequal initial inputs")
        if name == "ring":
            continue
        applied_change(anchor, d)
        comparisons[name] = compare(anchor, d)
        if schedule == "warm" and lag == 0:
            check(not comparisons[name]["changed_issued"], "No-delay control differs")
    return dict(arms=arms, comparisons=comparisons, costs=costs,
                source=sha256(path.read_bytes()).hexdigest())


def audit(seed: int, verify: bool) -> dict:
    controls = read(exp.OUT/f"source-{seed}.json")
    check(controls["seed"] == seed and controls["sources"] == exp.sources(seed)
          and controls["priors"]["ring"] == controls["priors"]["frozen"], "Changed prior")
    table = {}
    for panel, lag, schedule in product(exp.PANELS, LAGS, SCHEDULES):
        key = f"{panel}_{lag}_{schedule}"
        table[key] = load(seed, panel, lag, schedule, controls)
        print("AUDIT", seed, key, len(table[key]["arms"]), flush=True)
    out = dict(seed=seed, sources=exp.sources(seed), cells=table, script=sha256(Path(__file__).read_bytes()).hexdigest())
    exp.low.write(exp.OUT/f"audit-{seed}.json", out, verify)
    return out


def aggregate() -> dict:
    rows, inputs = [], {}
    for s in exp.SEEDS:
        path = exp.OUT/f"audit-{s}.json"
        row = read(path)
        check(s == row["seed"] and row["sources"] == exp.sources(s)
              and row["script"] == sha256(Path(__file__).read_bytes()).hexdigest(), "Stale audit")
        for p, lag, schedule in product(exp.PANELS, LAGS, SCHEDULES):
            source = exp.OUT/f"cell-{s}-{p}-{lag}-{schedule}.json"
            check(row["cells"][f"{p}_{lag}_{schedule}"]["source"] == sha256(source.read_bytes()).hexdigest(),
                  "Cell changed after validation")
        rows.append(row["cells"])
        inputs[str(s)] = sha256(path.read_bytes()).hexdigest()
    tests, results = [], {}
    flips = np.asarray(list(product((-1, 1), repeat=len(rows))))
    for schedule, (stage, lags), (panel, labels) in product(
            SCHEDULES, [*((str(q), [q]) for q in LAGS), ("delayed", [2, 4, 5])],
            [("pooled", exp.PANELS), ("T1", ["T1"]), ("L96", ["L96"])]):
        groups = [[r[f"{p}_{q}_{schedule}"] for p, q in product(labels, lags)] for r in rows]
        flat = [item for group in groups for item in group]
        arms, effects, cost = {}, {}, {}
        for name in MODES:
            counts = tally([x["arms"][name] for x in flat])
            counts["mse"] = counts["error_sum"]/counts["matured"] if counts["matured"] else None
            arms[name] = counts
            cost[name] = {}
            for k in flat[0]["costs"][name]:
                values = [x["costs"][name][k] for x in flat]
                cost[name][k] = max(values) if k.endswith("bytes") else sum(values)
            if name != "ring":
                metrics = tally([x["comparisons"][name] for x in flat])
                vec = np.asarray([sum(x["comparisons"][name]["net"] for x in group) for group in groups])
                check(vec.sum() == metrics["net"] == metrics["rescued"] - metrics["harmed"], "Lost pairs")
                effects[name] = dict(metrics, per_seed=vec.tolist(), delta=float(vec.sum()/counts["n"]),
                                     p_two=float((np.abs(flips@vec) >= abs(vec.sum())).mean()))
                if panel == "pooled" and stage == "delayed":
                    tests.append(effects[name])
        results[f"{schedule}_{panel}_{stage}"] = dict(arms=arms, effects=effects, cost=cost)
    high = 0.
    for i, effect in enumerate(sorted(tests, key=lambda r: r["p_two"])):
        high = max(high, min(1., effect["p_two"]*(len(tests)-i)))
        effect["p_holm"] = high
    return dict(scope="local_development_reused_delay_panels", audit_files=inputs, seeds=list(exp.SEEDS),
                corrected_family="ring minus each comparator, pooled positive lags, each schedule", tables=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--summary", action="store_true")
    group.add_argument("--seeds", type=int, nargs="+", choices=exp.SEEDS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.summary:
        result = aggregate()
        exp.low.write(exp.OUT/"summary.json", result, args.verify)
        for k, v in result["tables"].items():
            if "pooled" in k:
                print(k, {name: data["hits"] for name, data in v["arms"].items()})
    else:
        for seed in args.seeds:
            audit(seed, args.verify)
