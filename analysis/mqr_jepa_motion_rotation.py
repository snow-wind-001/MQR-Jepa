"""Independently recover the readouts with real SVD, then score every old rollout."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_motion_rotation as study

OUTPUT = study.frames.OUT/"rotation_checked.json"


def observe(data: dict, stat: np.ndarray) -> int:
    """Rebuild both geometries one observed prefix at a time."""
    total = 0
    for i in np.flatnonzero(data["plan"] == 1):
        n = int(data["valid"][i].sum())
        check(np.array_equal(data["valid"][i], np.arange(5) < n), "Hole in observations")
        if not n:
            continue
        total += n
        z = data["start"][i].astype(np.float64)
        x, y = [data[name][i, :n].astype(np.float64)-z for name in ("path", "observed")]
        for block in stat:
            block[0] += x.T@x
            block[1] += x.T@y
            block[2] += x.T@y[::-1]
            x = np.diff(x, axis=0, prepend=np.zeros_like(x[:1]))
            y = np.diff(y, axis=0, prepend=np.zeros_like(y[:1]))
    return total


def planes(cross: np.ndarray) -> tuple[np.ndarray, int]:
    """Use one right singular vector per pair. Build its companion with the skew form."""
    s = .5*(cross-cross.T)
    _, sigma, vt = np.linalg.svd(s)
    check(np.allclose(sigma[::2], sigma[1::2], atol=1.e-11), "Unpaired skew values")
    keep = sigma[::2] > 128*len(s)*np.finfo(float).eps*np.linalg.norm(cross)
    nu = sigma[::2][keep]
    if not len(nu):
        return vt[:0].reshape(0, 2, len(s)), 0
    a = vt[::2][keep]
    b = (s@a.T).T/nu[:, None]
    cut = np.searchsorted(np.cumsum(nu**2), .95*(nu@nu))
    return np.stack((a, b), 1), int((nu >= nu[cut]*(1.-1.e-10)).sum())


def spectral_gap(stat: np.ndarray) -> dict:
    """Minimum relative gap between consecutive retained primary frequencies."""
    if not np.any(stat):
        return dict(used=0, gap=None)
    c = .5*sum(x[1]/np.trace(x[0]) for x in stat)
    _, n = planes(c)
    frequencies = np.linalg.svd(.5*(c-c.T), compute_uv=False)[:2*n:2]
    gap = float(np.min(-np.diff(frequencies)/frequencies[:-1])) if n > 1 else None
    return dict(used=n, gap=gap)


def reference(stat: np.ndarray) -> tuple[np.ndarray, dict]:
    width = stat.shape[-1]
    eye = np.eye(width)
    if not np.any(stat):
        return np.stack([eye]*len(study.NAMES)), {m: 0 for m in ("adaptive", "anchored", "adjacent", "reverse")}
    unit = np.stack([x/np.trace(x[0]) for x in stat])
    g, c, reverse = .5*(unit[0]+unit[1])
    controls = {"frozen": eye}
    counts = {}
    for method, value in (("adaptive", c), ("adjacent", unit[1, 1]), ("anchored", unit[0, 1]), ("reverse", reverse)):
        uv, k = planes(value)
        counts[method] = k
        choices = [(method, k, 1.)]
        if method == "adaptive":
            choices.extend([("one", 1, 1.), ("four", 4, 1.), ("strong_prior", k, 10.)])
        for name, n, multiplier in choices:
            q = eye.copy()
            for pair in uv[:n]:
                t = pair@value@pair.T+np.eye(2)*multiplier/width
                v = np.array([np.trace(t), t[1, 0]-t[0, 1]])
                a, b = v/np.linalg.norm(v)
                q += pair.T@(np.array([[a, -b], [b, a]])-np.eye(2))@pair
            controls[name] = q
    controls["inverse"] = controls["adaptive"].T
    u, _, vt = np.linalg.svd(c.T+eye/width)
    d = np.ones(width)
    d[-1] = np.sign(np.linalg.det(u@vt))
    controls["full"] = (u@np.diag(d)@vt).T
    controls["scalar"] = eye*(np.trace(c)+1.)/(np.trace(g)+1.)
    controls["ridge"] = eye+np.linalg.lstsq(g+eye/width, c-g, rcond=None)[0]
    return np.stack([controls[m] for m in study.NAMES]), counts


def check_cell(key: str, data: dict, row: dict, maps: np.ndarray, origin: dict) -> tuple[dict, dict]:
    with np.load(study.CACHE/(key+".npz"), allow_pickle=False) as f:
        cache = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in cache.items()} == row["hashes"], "Different forecast cache")
    deviation = float(np.max(np.abs(cache["matrices"]-maps)))
    check(deviation < 1.e-9, "Independent rotation differs")
    idx = np.flatnonzero(data["plan"] == 1)
    start = data["start"][idx].astype(np.float64)
    p = data["path"][idx].astype(np.float64)
    pred = (p-start[:, None])[:, None]@maps
    pred = pred.transpose(0, 2, 1, 3)+start[:, None, None]
    error = float(np.max(np.abs(pred-cache["forecast"])))
    check(error < 1.e-5, "Wrong transformed path")
    z = cache["forecast"].astype(np.float64)
    file = study.frames.DEV/study.frames.PANELS[row["panel"]][0]/f"{key}-identity.json"
    parent = read(file)
    steps = np.asarray(parent["trace"]["live_steps"])
    slots = np.flatnonzero(steps > 25)
    check(np.array_equal(slots, data["slots"][idx]), "Reassigned slots")
    live = steps[slots, None] > np.arange(30, 50, 5)
    full = steps[slots] == 50
    check(np.array_equal(data["valid"][idx], steps[slots, None] >= np.arange(30, 55, 5))
          and row["full"] == full.sum() and row["eligible"] == live.sum(), "Stop count mismatch")
    with np.load(study.metric.CACHE/(key+".npz"), allow_pickle=False) as f:
        old = {name: f[name] for name in ("action", "index", "k", "plan", "live")}
    check(all(digest(x) == origin["arrays"][k] for k, x in old.items()), "Changed actor cache")
    ok = (old["plan"] == 1) & (old["k"] <= 4) & old["live"]
    i = old["index"][ok]-100
    t = old["k"][ok]-1
    check(len(i) == live.sum() and live[i, t].all() and np.array_equal(
        cache["target"][i, t], old["action"][ok, -1]), "Mismatch in reference actor")
    delta = cache["action"][i, t].astype(np.float64)-old["action"][ok, -1, None]
    true = data["observed"][idx].astype(np.float64)
    candidates = np.concatenate((start[full, None], true[full]), 1)
    distances = np.square(z[full, :, :, None]-candidates[:, None, None]).mean(-1)
    first = distances == distances.min(3, keepdims=True)
    right = (first*np.eye(6, dtype=int)[None, 1:, None]).sum(-1)/first.sum(-1)
    usable = live[:, 1:] & live[:, :-1]
    x, y = np.diff(z[:, :4], axis=1)[usable], np.diff(true[:, :4], axis=1)[usable]
    den = np.linalg.norm(x, axis=2)*np.linalg.norm(y, axis=1)[:, None]
    cos = np.divide(np.einsum("nmd,nd->nm", x, y), den, out=np.zeros_like(den), where=den > 0.)
    scores = dict(action=np.square(delta).mean(2), temporal=right.reshape(-1, len(maps)), action_cosine=cos,
                  endpoint=np.square(z[full, -1]-true[full, -1, None]).mean(2))
    for field, score in scores.items():
        other = cache["metric_"+field]
        check(np.allclose(score.mean(0), other.mean(0), rtol=1.e-12, atol=1.e-13)
              and score.shape == other.shape, "Wrong "+field)
    for field, slots_used in (("action", i), ("action_cosine", np.nonzero(usable)[0])):
        scores[field+"_per_start"] = np.stack([scores[field][slots_used == s].mean(0)
                                                for s in np.unique(slots_used)])
    return dict(matrix_error=deviation, path_error=error, rows=len(idx), measured=int(data["valid"][idx].sum()),
                full=int(full.sum()), active=int(live.sum())), scores


def audit() -> dict:
    result = read(study.OUTPUT)
    check(study.versions() == result["code"] and list(study.NAMES) == result["methods"], "Modified experiment")
    batches = study.prior.inputs()[0]
    original = read(study.metric.OUTPUT)
    check(len(batches) == 54 and set(result["records"]) == set(batches), "Missing real batch")
    rows, decisions, sensitivity = {}, [], {}
    for w in TRAIN:
        count, last = 0, None
        stat = np.zeros((2, 3, 192, 192))
        for label in study.frames.PANELS:
            group, all_values = result["panels"][label], []
            for key, meta in sorted(batches.items(), key=lambda p: p[1]["draw"]):
                if meta["weight"] != w or meta["panel"] != label:
                    continue
                if label == "source" or not all_values:
                    maps, planes_used = reference(stat)
                    gaps = spectral_gap(stat)
                data = study.enc.load(key, meta)
                row = result["records"][key]
                check(row["weight"] == w and row["panel"] == label and row["draw"] == meta["draw"]
                      and row["rows"] == count and row["planes"] == planes_used
                      and (last is None or last == row["before"]), "Changed history")
                rows[key], values = check_cell(key, data, row, maps, original["panels"][key])
                rows[key]["spectrum"] = gaps
                all_values.append(values)
                if label == "source":
                    count += observe(data, stat)
                else:
                    check(row["before"] == row["after"], "Evaluation was used to fit")
                check(count == row["after_count"], "Incorrect update count")
                last = row["after"]
            check(len(all_values) == 6, "Missing source split")
            for name in all_values[0]:
                raw = np.concatenate([r[name] for r in all_values])
                if name.endswith("_per_start"):
                    sensitivity.setdefault(label, {}).setdefault(str(w), {})[name] = dict(
                        n=len(raw), mean=dict(zip(study.NAMES, raw.mean(0).tolist(), strict=True)))
                    continue
                expect = group["weights"][str(w)]
                check(len(raw) == expect["counts"][name] and np.allclose(raw.mean(0),
                      [expect["scores"][name][m] for m in study.NAMES], atol=1.e-12, rtol=1.e-12),
                      "Aggregate mismatch")
    for label in study.motion.PANELS:
        panel = result["panels"][label]
        for field in ("temporal", "action", "endpoint", "action_cosine"):
            macro = {m: float(np.mean([x["scores"][field][m] for x in panel["weights"].values()]))
                     for m in study.NAMES}
            expected = (macro["adaptive"] < macro["frozen"] if field in ("action", "endpoint")
                        else macro["adaptive"] >= macro["frozen"])
            check(macro == panel["macro"][field] and expected == panel["passed"][field], "Wrong gate")
            decisions.append(expected)
    check(result["fork"] == all(decisions), "Screen decision differs")
    return dict(records=rows, per_start=sensitivity, parent=study.e1.sha256_file(study.OUTPUT),
                audit=study.e1.sha256_file(Path(__file__)), fork=all(decisions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    outcome = audit()
    study.frames.save(OUTPUT, outcome, parser.parse_args().verify)
    print("Verified orthogonal readouts", len(outcome["records"]))
