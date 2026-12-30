"""Independent direct-window checks of cumulative online UR5 fits, decisions and forecasts."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_ur5_response as old
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_ur5_horizons as run

sha, verify, horizons = run.sha, old.verify, old.HORIZONS
PRIOR = run.earlier.OUT
METHOD = "multi_ring1_online"
FILTERS = ("static", "ring1", "ring3", "ema", "ema1", "recent1", "recent3", "all")
NESTED = FILTERS[:3]
TIERS = tuple("multi_" + k + "_online" for k in NESTED)


def context(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "recent1":
        return np.vstack((np.zeros((1, 2)), x))
    if kind == "ema1":
        return lfilter([np.sqrt(.75)], [1., -.5], np.vstack((np.zeros((1, 2)), x)), axis=0)
    return old.contexts(np.vstack((x, np.zeros((1, 2)))), kind)[:, 2:]


def windows(u: np.ndarray, pos: np.ndarray, tau: float) -> dict:
    """Absolute endpoint differences and the minimum of all one-step influences."""
    amp = np.linalg.norm(u, axis=1)
    weights = (tau / np.maximum(amp, tau))**4
    padded = np.pad(weights, (25, 0), constant_values=1.)
    integrated = np.cumsum(np.vstack((np.zeros((1, 2)), u)), 0)
    result = {}
    for h in horizons:
        result[h] = dict(y=pos[h:] - pos[:-h], x=integrated[h:] - integrated[:-h],
                         w=np.lib.stride_tricks.sliding_window_view(padded, h+25).min(1))
    for k in FILTERS:
        states = context(u, k)
        for h in horizons:
            result[h][k] = states[h:] - states[:-h]
    return result


def solve(samples: list[dict]) -> dict:
    """Rebuild the augmented design using *all* past measured episodes at the current gain."""
    heads = {}
    for objective, family in (("one", NESTED), ("multi", FILTERS)):
        rows = [(h, rec[h]) for rec in samples for h in ((1,) if objective == "one" else horizons)]
        features = np.vstack([r["x"] for _, r in rows])
        y = np.vstack([r["y"] for _, r in rows])
        wt = np.concatenate([r["w"]/h for h, r in rows])
        for kind in family:
            name = objective + "_" + kind
            d = np.vstack([r[kind] for _, r in rows])
            heads[name] = old.solve(np.column_stack((features, d)), y, wt, False)
            if kind in ("ring1", "ring3"):
                g = heads[objective + "_static"]
                correction = old.solve(d, y - features @ g, wt, False)
                heads[name + "_anchor"] = np.vstack((g, correction))
    return heads


def forecast(u: np.ndarray, entry: dict, heads: dict, fixed: dict, h: int, deployed: int) -> dict:
    out = {}
    for mode, params in (("online", heads), ("fixed", fixed)):
        for name, w in params.items():
            basis = name.split("_")[1]
            out[name + "_" + mode] = entry["x"] @ w[:2] + entry[basis] @ w[2:]
    # Direct convolution with the future block only. Exchange weights on the last two prior requests.
    decay = np.sqrt(.5)
    future = np.lib.stride_tricks.sliding_window_view(u, h, axis=0)
    no_previous = future @ np.power(decay, np.arange(h, 0, -1))
    delta = entry["ring1"].copy()
    delta[2:] += (decay**(h+2) - decay**2 - decay**(h+1) + decay) * np.diff(u[:len(delta)-1], axis=0)
    w = heads["multi_ring1"]
    out["gain_only"] = entry["x"] @ w[:2]
    out["swap"] = out["gain_only"] + delta @ w[2:]
    out["reset"] = out["gain_only"] + no_previous @ w[2:]
    out["adaptive"] = out[TIERS[deployed]]
    return out


def select(losses: list[list[float]], index: int) -> int:
    """Check the consecutive-block criterion by column, outside the deployed selector."""
    if len(losses) < 3:
        return index
    z = np.asarray(losses[-3:])
    current = z[:, index, None]
    accepted = ((z < current) & (z <= .99 * current)).all(0)
    return next((i for i in range(3) if abs(i-index) == 1 and accepted[i]), index)


def check_selector(record: dict, losses: dict, indices: dict) -> None:
    check(set(record) == set(map(str, horizons)), "Missing order selection")
    for h in horizons:
        value = record[str(h)]
        check(value["index"] == indices[h], "Used a different deployment order")
        verify(np.asarray(value["recent"]), np.asarray(losses[h][-3:]), 1.e-15)


def check_weight(rows: list[dict], record: dict, tau: float) -> None:
    check(abs(record["threshold"] - tau) < 1.e-12, "Different robust threshold")
    for h in horizons:
        w = np.concatenate([r[h]["w"] for r in rows])
        check(record["windows"][str(h)] == dict(rows=len(w), downweighted=int((w<1).sum())),
              "Wrong number of fitted windows")


def aggregate(rows: dict, bounds: tuple) -> dict:
    ids = np.arange(*bounds)
    groups = np.unique(ids//4)
    rng = np.random.default_rng(34519)
    blocks = (groups[:, None] == (ids//4)).astype(float)
    w = blocks[rng.integers(len(groups), size=(10000, len(groups)))].sum(1)
    w /= w.sum(1, keepdims=True)
    names = list(run.study.METHODS)
    result = {}
    for h in horizons:
        items = [rows[str(i)][str(h)] for i in ids]
        err = np.asarray([[row["metrics"][k]["mse"] for k in names] for row in items])
        delta = err - err[:, names.index(METHOD), None]
        lo, hi = np.quantile(w @ delta, [.025, .975], axis=0)
        metrics = {}
        for j, name in enumerate(names):
            values = delta[:, j]
            metrics[name] = dict(mse=float(err[:, j].mean()), rms=float(np.sqrt(err[:, j].mean())),
                bias=np.mean([r["metrics"][name]["bias"] for r in items], 0).tolist(),
                wins=int((values > 0).sum()), losses=int((values < 0).sum()),
                difference=float(values.mean()), interval=[float(lo[j]), float(hi[j])])
        result[str(h)] = dict(episodes=len(ids), blocks=len(groups), total=sum(r["origins"] for r in items),
                              metrics=metrics, orders=[r["order"] for r in items])
    return result


def audit(args) -> None:
    out, cache = run.folders(args.pilot)
    cfg = read(out / "design.json")
    get = read if args.pilot else run.receipt.verified
    submitted = get(out / "submitted.json")
    n, batches = run.earlier.blocks(args.pilot)
    check(cfg == run.design(cfg["gpu"]) and cfg["primary"] == METHOD and cfg["tiers"] == list(TIERS)
          and sha(out / "design.json") == submitted["design"]
          and set(submitted["blocks"]) == set(map(str, batches)), "Incomplete response stream")
    commits = {}
    for i in batches:
        rec = out / f"batch-{i}.json"
        check(sha(rec) == submitted["blocks"][str(i)]["commit"], "Unbound command response")
        commits[i] = run.storage.retrieve(cache / f"{i}.npz", read(rec)["arrays"])
    u, position = old.load(batches[-1]+4)
    norms = np.linalg.norm(np.concatenate(u[:n]), axis=1)
    tau = np.median(norms) + 6 * 1.4826 * np.median(abs(norms-np.median(norms)))
    data = [windows(a, p, tau) for a, p in zip(u, position, strict=True)]
    check_weight(data[:n], submitted["support"], tau)
    if not args.pilot:
        previous = get(PRIOR / "submitted.json")
        get(PRIOR / "scores.json")
    rows, losses, indices = {}, {h: [] for h in horizons}, dict.fromkeys(horizons, 0)
    max_head = max_pred = max_old = 0.
    post = None
    methods = set(cfg["methods"])
    for i in [*batches, batches[-1]+4]:
        heads = solve(data[:i])
        if i == n:
            fixed = heads
        if i not in commits:
            last = run.storage.retrieve(cache / "final.npz", post)
            check(set(last) == set(heads), "Missing final heads")
            for k in heads:
                max_head = max(max_head, verify(heads[k], last[k]))
            break
        item = read(out / f"batch-{i}.json")
        check_selector(item["order"], losses, indices)
        counts = list(map(len, u[i:i+4]))
        commands = np.stack([np.pad(a, ((0, max(counts)-len(a)), (0, 0))) for a in u[i:i+4]])
        check(counts == item["lengths"] and digest(commands) == item["requests"], "Mixed command batches")
        arrays = commits[i]
        check(set(arrays) == set(heads) | {f"{k}_{h}" for k in methods for h in horizons}
              and (post is None or post == {k: digest(arrays[k]) for k in heads}), "Missing online weights")
        for key in heads:
            max_head = max(max_head, verify(arrays[key], heads[key]))
        if not args.pilot:
            before = PRIOR / f"batch-{i}.json"
            check(sha(before) == previous["blocks"][str(i)]["commit"], "Unverified old baseline")
            baseline = run.storage.retrieve(run.earlier.folders(False)[1] / f"{i}.npz", read(before)["arrays"])
            max_old = max(max_old, verify(arrays["one_static"], baseline["static"], 1.e-12))
            for h in horizons:
                for mode in ("online", "fixed"):
                    name = f"static_{mode}_{h}"
                    max_old = max(max_old, verify(arrays["one_" + name], baseline[name], 1.e-12))
        update = submitted["blocks"][str(i)]["update"]
        check_weight(data[i:i+4], update, tau)
        post = submitted["blocks"][str(i)]["next"]
        offsets = dict.fromkeys(horizons, 0)
        for e in range(i, i+4):
            row = rows[str(e)] = {}
            for h in horizons:
                entry = data[e][h]
                expected = forecast(u[e], entry, heads, fixed, h, indices[h])
                check(set(expected) == methods, "Unexpected response")
                size = len(entry["y"])
                sl = slice(offsets[h], offsets[h]+size)
                offsets[h] += size
                metrics = {}
                for method, prediction in expected.items():
                    actual = arrays[f"{method}_{h}"][sl]
                    max_pred = max(max_pred, verify(prediction, actual))
                    residual = actual - entry["y"]
                    metrics[method] = dict(mse=float(np.mean(residual**2)), bias=(residual.mean(0)/h).tolist())
                row[str(h)] = dict(origins=size, metrics=metrics, order=indices[h])
        for h in horizons:
            check(all(len(arrays[f"{k}_{h}"]) == offsets[h] for k in methods), "Unscored origin")
            scores = np.mean([[rows[str(e)][str(h)]["metrics"][k]["mse"] for k in TIERS]
                              for e in range(i, i+4)], 0)
            verify(scores, np.asarray(update["losses"][str(h)]), 1.e-15)
            losses[h].append(scores.tolist())
            indices[h] = select(losses[h], indices[h])
        check_selector(update["order"], losses, indices)
        print("Checked UR5 horizon responses", i, flush=True)
    if not args.pilot:
        check(n == 80 and len(rows) == 56 and len(norms) == 16830, "Wrong UR5 population")
        result = dict(receipt=sha(out / "submitted.json"), records=rows, max_head=max_head,
                      max_prediction=max_pred, max_reference=max_old,
                      summary={k: aggregate(rows, bounds) for k, bounds in old.PANELS.items()})
        run.receipt.seal(out / "scores.json", result, args.verify)
    print("Verified UR5 horizon scores", len(rows), len(methods), flush=True)


if __name__ == "__main__":
    audit(run.earlier.options())
