"""Independent temporal retrieval, eligibility and actuator-readout checks on old PushT data."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments import mqr_jepa_actor_control as plans
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc

OUT = frames.OUT/"content.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_arrival_content_protocol.md"


def similarity(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 2.*(x*y).sum(-1, keepdims=True)/np.maximum((x*x+y*y).sum(-1, keepdims=True), 1.e-24)


def query(mode: str, start: np.ndarray, path: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """NumPy geometric reference using unit directions and trigonometric rotations."""
    d = path[:, -1]-start
    if mode in ("scale", "endpoint"):
        return d
    delta = np.diff(np.concatenate((start[:, None], path), 1), axis=1)
    if mode == "fifo":
        visual = (delta*similarity(actions, actions[:, -1:])).sum(1)
    else:
        u = actions if mode != "no_action" else np.zeros_like(actions)
        joint = np.concatenate((delta/np.sqrt(delta.shape[-1]), u/np.sqrt(u.shape[-1])), axis=-1)
        h = np.zeros_like(joint[:, 0])
        s = np.ones_like(h[:, :1])
        order = list(range(path.shape[1]))
        if mode == "swap" and len(order) >= 3:
            order[1], order[2] = order[2], order[1]
        for i in order:
            x = joint[:, i]
            norm = np.linalg.norm(x, axis=1, keepdims=True)
            unit = x/np.maximum(norm, 1.e-30)
            theta = np.arctan(norm)
            sine, cosine = np.sin(theta), np.cos(theta)
            if mode in ("last", "sum", "ema"):
                h = {"last": 0., "sum": 1., "ema": .5}[mode]*h+sine*unit
            else:
                along = (unit*h).sum(1, keepdims=True)
                h = h+unit*(s*sine+(cosine-1)*along)
                s = s*cosine-along*sine
        visual = h[:, :start.shape[1]]
    return visual*(np.linalg.norm(d, axis=1, keepdims=True)/
                   np.maximum(np.linalg.norm(visual, axis=1, keepdims=True), 1.e-12))


def reference(arm: str, coeff: dict, first: tuple | None, start: np.ndarray,
              path: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Reconstruct an actor input without importing the PyTorch writer or readout."""
    end, k = path[:, -1], path.shape[1]
    if arm == "frozen" or (arm == "early_ring" and k > 2):
        return end
    objective, mode = arm.split("_", 1)
    params = coeff[f"{int(first is not None)}_{k}_{mode}"]["coef"]
    w = params["joint" if objective == "early" else objective]
    if w is None:
        return end
    delta = np.diff(np.concatenate((start[:, None], path), 1), axis=1)
    features = [end-start]
    if mode != "scale":
        features.append(end)
        if k > 1:
            features.append(delta[:, -1])
            if mode == "fifo":
                features.extend(delta[:, i] for i in range(k-2))
            if mode != "endpoint":
                features.append(query(mode, start, path, actions))
        if first is not None and mode != "no_feedback":
            error = start-first[1][:, -1]
            if mode == "wrong_feedback":
                error = np.roll(error, error.shape[1]//2, axis=1)
            method = "endpoint" if mode == "endpoint_key" else mode
            confidence = similarity(query(method, *first), query(method, start, path, actions))
            features.extend((error, confidence*error))
    return end + sum(v*c for v, c in zip(features, w, strict=True))


def actor_inputs(data: dict, arrays: dict, coeff: dict, arms: tuple[str, ...]) -> dict:
    slots = arrays["slots"]
    first = tuple(data[k][slots].astype(np.float64) for k in ("start", "path", "commands"))
    start = data["start"][len(data["start"])-len(slots):].astype(np.float64)
    deviations = {}
    for i, arm in enumerate(arms):
        cmd, raw, observed = (arrays[k][i].astype(np.float64) for k in ("commands", "raw", "inputs"))
        check(np.array_equal(observed[:, 0], start), "Wrong initial representation")
        errors = []
        for k in range(1, 5):
            expected = reference(arm, coeff, first, start, raw[:, :k], cmd[:, :k])
            errors.append(float(np.abs(expected-observed[:, k]).max()))
            check(np.allclose(expected, observed[:, k], atol=1.e-5, rtol=2.e-5), "Actor input discrepancy")
        deviations[arm] = errors
    return deviations


def temporal(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Top-1 among [start,5,...,25], shapes [N,5,M,D] and [N,6,D] to [N,5,M]."""
    check(predicted.ndim == 4 and predicted.shape[1] == 5 and
          actual.shape == (len(predicted), 6, predicted.shape[-1]), "Incorrect temporal candidates")
    value = []
    for k in range(5):
        mse = ((predicted[:, k, :, None].astype(np.float64)-actual[:, None])**2).mean(3)
        best = mse == mse.min(2, keepdims=True)
        value.append(best[:, :, k+1]/best.sum(2))
    return np.stack(value, axis=1)


def cross_scene(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Mean squared error of each forecast versus all other measured motions in this draw."""
    n = len(pred)
    check(n > 1, "Insufficient negatives")
    x, y = pred.astype(np.float64), true.astype(np.float64)
    energy = np.square(y).sum(1)
    return (np.square(x).sum(2) + (energy.sum()-energy[:, None]-
            2*(x*(y.sum(0)-y)[:, None]).sum(2))/(n-1))/x.shape[2]


def audit_scores(key: str, file: Path, record: dict, data: dict, stops: np.ndarray) -> dict:
    with np.load(file, allow_pickle=False) as f:
        a = {name: f[name] for name in f.files}
    check({name: digest(v) for name, v in a.items()} == record["arrays"], "Modified cache "+key)
    rows, k = a["index"], a["k"].astype(int)-1
    slots = data["slots"][rows]
    times = 25*data["plan"][rows]+(k+1)*5
    all_targets = {(slot, t) for slot, end in enumerate(stops) for t in range(5, end+1, 5)}
    check(len(k) == len(all_targets) and set(zip(slots, times, strict=True)) == all_targets
          and np.array_equal(a["live"], times < stops[slots]) and np.array_equal(a["plan"], data["plan"][rows])
          and np.array_equal(a["source"], data["sources"][rows]), "Wrong stop or source")
    zerr = a["forecast"].astype(np.float64)-data["observed"][rows, k, None]
    aerr = a["action"][:, :-1].astype(np.float64)-a["action"][:, -1:]
    for name, err in (("z_mse", zerr), ("a_mse", aerr)):
        check(np.allclose(np.einsum("nmd,nmd->nm", err, err)/err.shape[-1], a[name],
                          atol=1.e-14, rtol=1.e-13), "Mismatched residuals")
    return a


def complete(data: dict, a: dict, methods: tuple) -> dict:
    seen = np.flatnonzero((data["plan"] == 1) & data["valid"][:, -1])
    check(len(seen) > 1, "No comparable completed rollouts")
    start = data["start"][seen]
    true = np.concatenate((start[:, None], data["observed"][seen]), axis=1)
    rows = []
    for k in range(1, 6):
        mask = np.isin(a["index"], seen) & (a["k"] == k)
        check(np.array_equal(a["index"][mask], seen), "Missing matched timestep")
        rows.append(a["forecast"][mask])
    predicted = np.stack(rows, 1)
    predicted = np.concatenate((predicted, true[:, 1:, None]), axis=2)
    d, motion = predicted[:, -1].astype(np.float64)-start[:, None], true[:, -1].astype(np.float64)-start
    wrong = cross_scene(d, motion)
    right = np.square(d-motion[:, None]).mean(2)
    ranks = [spectrum(m)["rank"] for m in np.swapaxes(d, 0, 1)]
    scores = temporal(predicted, true)
    touched = (data["contact"][seen].sum(1) > 0)
    check(scores.shape[2] == len(methods), "Missing retrieval method")
    return dict(n=len(seen), contact=int(touched.sum()), by_time=scores.mean(0).tolist(),
                free_sum=scores[~touched].mean(1).sum(0).tolist(),
                contact_sum=scores[touched].mean(1).sum(0).tolist(), rank=ranks,
                paired=right.mean(0).tolist(), cross=wrong.mean(0).tolist())


def aggregate(reports: list, arms: tuple) -> dict:
    n = sum(r["n"] for r in reports)
    touched = sum(r["contact"] for r in reports)
    result = dict(n=n, contact_rows=touched)
    for name in ("paired", "cross", "rank", "by_time", "free_sum", "contact_sum"):
        values = np.array([r[name] for r in reports])
        if name.endswith("_sum"):
            den = touched if name == "contact_sum" else n-touched
            if den == 0:
                continue
            mean = values.sum(0)/den
        else:
            mean = np.average(values, weights=[r["n"] for r in reports], axis=0)
        if name == "by_time":
            result["time_mean"] = dict(zip(arms, mean.mean(0).tolist(), strict=True))
            mean = mean.T
        result[name.removesuffix("_sum")] = dict(zip(arms, mean.tolist(), strict=True))
    return result


def audit() -> dict:
    first = read(metric.prior.OUTPUT)
    prior = read(metric.prior.REPORT)
    second = read(metric.OUTPUT)
    encoded = read(enc.OUTPUT)
    controls = read(plans.OUTPUT)
    check(sorted(first["panels"]) == sorted(second["panels"]) == sorted(encoded["panels"])
          and controls["code"] == plans.versions() and second["setup"] == metric.version()
          and metric.prior.inputs()[1] == first["inputs"], "Unverified parent study")
    entries, cohorts, control_err = {}, Counter(), {}
    evidence, summaries = {}, {}
    names = (*plans.ARMS, "observed")
    for key, info in sorted(second["panels"].items()):
        w, label = info["weight"], info["panel"]
        data = enc.load(key, encoded["panels"][key])
        row = read(frames.DEV/frames.PANELS[label][0]/f"{key}-identity.json")
        stops = np.array(row["trace"]["live_steps"])
        for tag, folder, record, methods in (("visual", metric.prior.CACHE, first, metric.prior.METHODS),
                                             ("joint", metric.CACHE, second, plans.ARMS)):
            a = audit_scores(key, folder/(key+".npz"), record["panels"][key], data, stops)
            for group in ("endpoint", "next_action"):
                mask = (a["plan"] == 1) & ((a["k"] == 5) if group == "endpoint" else ((a["k"] < 5) & a["live"]))
                index = tag, str(w), label, group
                entry = evidence.setdefault(index, dict(n=0, z_mse=np.zeros(len(methods)), a_mse=np.zeros(len(methods))))
                entry["n"] += int(mask.sum())
                for name in ("a_mse", "z_mse"):
                    entry[name] += a[name][mask].sum(0)
        if label == "source":
            for j in (0, 1):
                for k in range(1, 6):
                    ids = np.flatnonzero(data["plan"] == j)
                    left = stops[data["slots"][ids]]-j*25-5*k
                    cohorts[w, j, k, "n"] += int((left >= 0).sum())
                    cohorts[w, j, k, "live"] += int((left > 0).sum()) if k < 5 else 0
        else:
            values = plans.load(key, controls["panels"][key]["arrays"])
            control_err[key] = actor_inputs(data, values, second["weights"][str(w)]["frozen"]["fits"], plans.ARMS)
        entries[key] = dict(weight=w, panel=label, **complete(data, a, names))
    for (tag, w, label, group), item in evidence.items():
        source, methods = (prior, metric.prior.METHODS) if tag == "visual" else (second, plans.ARMS)
        old = source["diagnostics"][label]["checkpoints"][w][group]
        check(old["n"] == item["n"] and all(
            np.allclose(item[s]/old["n"], [old[s][m] for m in methods], atol=1.e-13, rtol=1.e-13)
            for s in ("z_mse", "a_mse")), "Primary outcome changed")
    for w in TRAIN:
        for m in metric.MODES:
            for j in (0, 1):
                for k in range(1, 6):
                    fit = second["weights"][str(w)]["frozen"]["fits"][f"{j}_{k}_{m}"]
                    check(all(fit[s] == cohorts[w, j, k, s] for s in ("n", "live")), "Incorrect support")
    for label in frames.PANELS:
        by_weight = {str(w): aggregate([r for r in entries.values() if r["panel"] == label and r["weight"] == w],
                                        names) for w in TRAIN}
        macro = {}
        for field in ("time_mean", "rank", "paired", "cross", "by_time", "contact", "free"):
            if all(isinstance(x.get(field), dict) for x in by_weight.values()):
                macro[field] = {m: np.mean([x[field][m] for x in by_weight.values()], 0).tolist() for m in names}
        summaries[label] = dict(weights=by_weight, macro=macro)
    return dict(script=e1.sha256_file(Path(__file__)), protocol=e1.sha256_file(PROTOCOL),
                sources={p.name: e1.sha256_file(p) for p in (enc.OUTPUT, metric.prior.OUTPUT,
                         metric.prior.REPORT, metric.OUTPUT, plans.OUTPUT)}, methods=list(names), entries=entries,
                readout_errors=control_err, summary=summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = audit()
    frames.save(OUT, result, args.verify)
    print("Checked", len(result["entries"]), len(result["readout_errors"]))
