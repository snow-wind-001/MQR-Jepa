"""Rebuild the UR5 responses using causal scalar filters and augmented least squares."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_ur5_response as study

sha, assets = study.sha, study.assets
KEYS = {"scalar": "static", "plain": "static", "plain_ring": "ring3", "static": "static", "ring1": "ring1",
        "ring3": "ring3", "ema": "ema", "recent3": "recent3", "all": "all"}
HORIZONS = (1, 5, 15, 25)
PANELS = {"all": (80, 136), "validation": (80, 104), "remaining": (104, 122), "original": (122, 136)}


def load(end: int) -> tuple:
    import pyarrow.parquet as pq

    lengths = pq.read_table(assets.BASE / assets.EPISODES, columns=["length"])["length"].to_numpy()[:end]
    indices = np.cumsum(np.r_[0, lengths])
    frames = pq.read_table(assets.BASE / assets.DATA, filters=[("episode_index", "<", end)])
    check(np.array_equal(np.arange(indices[-1]), frames["index"].to_numpy()) and
          np.array_equal(np.repeat(np.arange(end), lengths), frames["episode_index"].to_numpy()),
          "Unexpected recording row")
    u = np.array(frames["action"].to_pylist())[:, :2]
    p = np.array(frames["observation.state"].to_pylist())[:, :2]
    splits = list(zip(indices[:-1], indices[1:], strict=True))
    return [u[a:b-1] for a, b in splits], [p[a:b] for a, b in splits]


def contexts(x: np.ndarray, kind: str) -> np.ndarray:
    """Filter time is strictly prior to the corresponding query."""
    result = [x]
    if kind.startswith("ring"):
        a = np.sqrt(.5)
        signal = x
        for _ in range(int(kind[-1])):
            state = lfilter([0., a], [1., -a], signal, axis=0)
            result.append(state)
            signal = a * (signal - state)
    elif kind == "ema":
        for pole in (.25, .5, .875):
            result.append(lfilter([0., np.sqrt(1.-pole**2)], [1., -pole], x, axis=0))
    elif kind in ("all", "recent3"):
        for lag in range(1, 26 if kind == "all" else 4):
            result.append(np.pad(x, ((lag, 0), (0, 0)))[:len(x)])
    else:
        check(kind == "static", "Unknown response")
    return np.concatenate(result, axis=1)


def solve(a: np.ndarray, y: np.ndarray, wt: np.ndarray, scalar: bool) -> np.ndarray:
    """Minimize an explicit weighted and ridge-augmented system with a direct SVD."""
    left = a * np.sqrt(wt[:, None])
    right = y * np.sqrt(wt[:, None])
    if scalar:
        left = left.reshape(-1, 1)
        right = right.reshape(-1, 1)
    ridge = np.sqrt(.001 * (left**2).sum(0))
    mat = np.vstack((left, np.diag(ridge)))
    target = np.pad(right, ((0, len(ridge)), (0, 0)))
    answer = np.linalg.lstsq(mat, target, rcond=None)[0]
    return np.eye(2)*answer[0, 0] if scalar else answer


def verify(a, b, tolerance=2.e-10) -> float:
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "Malformed UR5 arrays")
    gap = float(np.max(abs(a-b), initial=0.))
    check(gap < tolerance, "Different numerical response %.4g" % gap)
    return gap


def adjusted(u: np.ndarray, inputs: np.ndarray, head: np.ndarray, h: int) -> dict:
    """Replace the part of the response due to history using scalar impulse convolution."""
    impulse = np.zeros_like(u)
    impulse[0, 0] = 1.
    coeff = contexts(impulse, "ring3")[:, ::2].T
    basis = coeff.T @ head.reshape(4, 4)
    future = np.lib.stride_tricks.sliding_window_view(u, h, axis=0).transpose(0, 2, 1)
    current = np.lib.stride_tricks.sliding_window_view(inputs @ head, h, axis=0).sum(-1)
    reset = (future[:, :, :, None] * np.cumsum(basis[:h], 0)[::-1].reshape(h, 2, 2)).sum((1, 2))
    altered = current.copy()
    # An older request affects the horizon by a sum of response matrices. Swap their contributions.
    diff = np.diff(u[:len(altered)], axis=0)[:-1]
    if len(diff):
        # More impulse terms than the episode can only arise when there is no swap to perform.
        altered[2:] += diff @ (basis[h+1] - basis[1]).reshape(2, 2)
    return dict(reset=reset, swap=altered, muted=future.sum(1) @ head[:2])


def predictions(u, feature, start, live, h):
    output = {"command": np.lib.stride_tricks.sliding_window_view(u, h, axis=0).sum(-1),
              "zero": np.zeros((len(u)+1-h, 2))}
    for name, kind in KEYS.items():
        a = feature[kind]
        for tag, weights in (("fixed", start), ("online", live)):
            delta = a @ weights[name]
            output[name + "_" + tag] = np.cumsum(np.pad(delta, ((1, 0), (0, 0))), 0)[h:] - np.cumsum(
                np.pad(delta, ((1, 0), (0, 0))), 0)[:-h]
    output.update(adjusted(u, feature["ring3"], live["ring3"], h))
    return output


def aggregate(rows: dict, bounds: tuple) -> dict:
    ids = np.arange(*bounds)
    methods = study.temporal.METHODS
    rng = np.random.default_rng(34519)
    # Resample the original four-episode blocks, including partial blocks at the two historical boundaries.
    blocks = np.unique(ids // 4)
    weights = np.stack([ids // 4 == group for group in blocks]).astype(float)
    w = weights[rng.integers(len(blocks), size=(10000, len(blocks)))].sum(1)
    w /= w.sum(1, keepdims=True)
    result = {}
    for h in HORIZONS:
        table = [rows[str(i)][str(h)] for i in ids]
        count = sum(r["origins"] for r in table)
        err = np.array([[r["metrics"][k]["mse"] for k in methods] for r in table])
        delta = err - err[:, methods.index(study.PRIMARY), None]
        lo, hi = np.quantile(w @ delta, [.025, .975], axis=0)
        values = {}
        for j, key in enumerate(methods):
            values[key] = dict(mse=float(err[:, j].mean()), rms=float(np.sqrt(err[:, j].mean())),
                               bias=np.mean([r["metrics"][key]["bias"] for r in table], 0).tolist(),
                               difference=float(delta[:, j].mean()), wins=int((delta[:, j] > 0).sum()),
                               losses=int((delta[:, j] < 0).sum()), interval=[float(lo[j]), float(hi[j])])
        result[str(h)] = dict(episodes=len(ids), blocks=len(blocks), total=count, metrics=values)
    return result


def audit(args) -> None:
    out, cache = study.folders(args.pilot)
    cfg = read(out / "design.json")
    receipt = (read if args.pilot else study.receipt.verified)(out / "submitted.json")
    n, batches = study.blocks(args.pilot)
    check(cfg == study.design(cfg["gpu"]) and sha(out / "design.json") == receipt["design"]
          and set(receipt["blocks"]) == set(map(str, batches)), "Changed UR5 parameters")
    committed = {}
    for i in batches:
        path = out / f"batch-{i}.json"
        check(sha(path) == receipt["blocks"][str(i)]["commit"], "Missing or altered batch")
        committed[i] = study.storage.retrieve(cache / f"{i}.npz", read(path)["arrays"])
    previous = None
    u, pos = load(batches[-1]+4)
    transitions = [np.diff(p, axis=0) for p in pos]
    lengths = [np.linalg.norm(x, axis=1) for x in u]
    q = np.concatenate(lengths[:n])
    tau = np.median(q) + 6 * 1.4826 * np.median(abs(q-np.median(q)))
    highest = [np.maximum.reduce([np.pad(r, (k, 0))[:len(r)] for k in range(26)]) for r in lengths]
    weight = [(tau / np.maximum(tau, r))**4 for r in highest]
    features = [{k: contexts(x, k) for k in set(KEYS.values())} for x in u]
    rows, largest = {}, 0.
    head_gap = 0.
    method_ids = set(study.temporal.METHODS)
    for i in [*batches, batches[-1]+4]:
        y = np.concatenate(transitions[:i])
        all_w = np.concatenate(weight[:i])
        group = {kind: np.vstack([f[kind] for f in features[:i]]) for kind in set(KEYS.values())}
        heads = {key: solve(group[kind], y, np.ones_like(all_w) if key in ("scalar", "plain", "plain_ring")
                            else all_w, key == "scalar") for key, kind in KEYS.items()}
        if i == n:
            fixed = heads
            update = receipt["support"]
            support = all_w
        else:
            update = receipt["blocks"][str(i-4)]["update"]
            support = np.concatenate(weight[i-4:i])
        check(abs(update["threshold"] - tau) < 1.e-12 and update["rows"] == len(support)
              and update["downweighted"] == int((support < 1.).sum()), "Changed training influence")
        if i not in committed:
            final = study.storage.retrieve(cache / "final.npz", previous)
            for name in KEYS:
                head_gap = max(head_gap, verify(final[name], heads[name]))
            break
        data = committed[i]
        fields = {f"{k}_{h}" for k in method_ids for h in HORIZONS}
        check(set(data) == set(KEYS) | fields and (not previous or
              previous == {k: digest(data[k]) for k in KEYS}), "Wrong forecast or update order")
        previous = receipt["blocks"][str(i)]["next"]
        for name in KEYS:
            head_gap = max(head_gap, verify(data[name], heads[name]))
        count = [len(x) for x in u[i:i+4]]
        block = np.stack([np.pad(x, ((0, max(count)-len(x)), (0, 0))) for x in u[i:i+4]])
        ref = read(out / f"batch-{i}.json")
        check(count == ref["lengths"] and digest(block) == ref["requests"], "Wrong UR5 commands")
        offsets = dict.fromkeys(HORIZONS, 0)
        for e in range(i, i+4):
            per_episode = rows[str(e)] = {}
            for h in HORIZONS:
                actual = pos[e][h:] - pos[e][:-h]
                predictions_h = predictions(u[e], features[e], fixed, heads, h)
                check(set(predictions_h) == method_ids, "Unexpected control")
                sl = slice(offsets[h], offsets[h]+len(actual))
                offsets[h] += len(actual)
                scores = {}
                for name, forecast in predictions_h.items():
                    submitted = data[f"{name}_{h}"][sl]
                    largest = max(largest, verify(forecast, submitted))
                    diff = submitted - actual
                    scores[name] = dict(mse=float(np.square(diff).mean()), bias=(diff.mean(0)/h).tolist())
                per_episode[str(h)] = dict(origins=len(actual), metrics=scores)
        check(all(len(data[f"{name}_{h}"]) == at for h, at in offsets.items() for name in method_ids),
              "Extra or missing forecasts")
        print("Checked UR5 response", i, flush=True)
    mask = q > .04
    err = np.square(np.concatenate(u[:n]) - np.concatenate(transitions[:n])).sum(1)
    episodes = np.repeat(np.arange(n), [len(x) for x in u[:n]])
    support_detail = dict(n=len(q), exceed=int(mask.sum()), ids=np.unique(episodes[mask]).tolist(),
                          share=float(err[mask].sum() / err.sum()), tau=float(tau))
    if not args.pilot:
        check(len(rows) == 56 and n == 80 and len(q) == 16830, "Incomplete UR5 denominator")
        result = dict(receipt=sha(out / "submitted.json"), records=rows, support=support_detail,
                      max_head=head_gap, max_prediction=largest,
                      summary={k: aggregate(rows, v) for k, v in PANELS.items()})
        study.receipt.seal(out / "scores.json", result, args.verify)
    print("Verified UR5 physical responses", len(rows), len(method_ids), flush=True)


if __name__ == "__main__":
    audit(study.options())
