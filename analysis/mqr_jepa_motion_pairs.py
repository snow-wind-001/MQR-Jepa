"""Compare consecutive visual forecast changes with actual motion, avoiding background identity."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_actor_control as plans
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc

OUTPUT = frames.OUT/"motion_pairs.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_motion_pairs_protocol.md"
NAMES = (*plans.ARMS, "still", "first_direction", "observed")


def measure(predicted: np.ndarray, actual: np.ndarray) -> dict:
    """Compute exact tie-aware assignment for [pairs,methods,features] and [pairs,features]."""
    check(predicted.ndim == 3 and actual.shape == predicted[:, 0].shape, "Motion shape mismatch")
    u, v = predicted.astype(np.float64), actual.astype(np.float64)[:, None]
    dot = (u*v).sum(2)
    pred, true = np.linalg.norm(u, axis=2), np.linalg.norm(v, axis=2)
    return dict(pair=.5+.5*np.sign(dot), mse=np.square(u-v).mean(2),
                cosine=np.divide(dot, pred*true, out=np.zeros_like(dot), where=pred*true > 0),
                amplitude=np.divide(pred, true, out=np.zeros_like(pred), where=true > 0),
                rms=true[:, 0]/np.sqrt(v.shape[-1]))


def pairs(data: dict, archive: dict) -> dict:
    """Construct only physically observed pairs, in the original order of live slots."""
    z = archive["forecast"]
    live = data["plan"] == 1
    rows = {}
    table = np.full((len(data["start"]), 5), -1, dtype=int)
    table[archive["index"], archive["k"]-1] = np.arange(len(z))
    check(np.array_equal(table >= 0, data["valid"]), "Invalid step assignment")
    for k in range(1, 5):
        idx = np.flatnonzero(live & data["valid"][:, k])
        if not len(idx):
            continue
        a, b = table[idx, k-1], table[idx, k]
        dz = z[b].astype(np.float64)-z[a]
        y = data["observed"][idx, k].astype(np.float64)-data["observed"][idx, k-1]
        start = data["path"][idx, 0].astype(np.float64)-data["start"][idx]
        pred = np.concatenate([dz, np.zeros_like(y[:, None]), start[:, None], y[:, None]], axis=1)
        record = measure(pred, y)
        record.update(full=data["valid"][idx, -1], end=np.full(len(idx), 5*(k+1)))
        for name, x in record.items():
            rows.setdefault(name, []).append(x)
    return {k: np.concatenate(v) for k, v in rows.items()}


def assess(data: dict, tau: float) -> dict:
    motion = data["rms"] > tau
    masks = {"all": np.ones(len(motion), dtype=bool), "full": data["full"], "motion": motion,
             "near_still": ~motion, "full_motion": motion & data["full"]}
    for end in (10, 15, 20, 25):
        masks[str(end)] = data["end"] == end
    result = {}
    for name, mask in masks.items():
        row = dict(n=int(mask.sum()), zeros=int((mask & (data["rms"] == 0)).sum()))
        if mask.any():
            for s in ("pair", "cosine", "mse"):
                row[s] = dict(zip(NAMES, data[s][mask].mean(0).tolist(), strict=True))
            if name in ("motion", "full_motion"):
                row["median_ratio"] = dict(zip(NAMES, np.median(data["amplitude"][mask], 0).tolist(), strict=True))
            check(row["pair"]["still"] == .5, "Constant forecast assigned a direction")
        result[name] = row
    return result


def report() -> dict:
    records = read(metric.OUTPUT)
    encoded = read(enc.OUTPUT)["panels"]
    control = read(plans.OUTPUT)
    check(records["setup"] == metric.version() and control["code"] == plans.versions(), "Inconsistent records")
    results, thresholds, tables = {}, {}, {}
    for label in frames.PANELS:
        by_weight = {}
        for w in TRAIN:
            items = []
            for key, meta in sorted(records["panels"].items()):
                if meta["weight"] != w or meta["panel"] != label:
                    continue
                data = enc.load(key, encoded[key])
                if label != "source":
                    slot = plans.load(key, control["panels"][key]["arrays"])["slots"]
                    check(np.array_equal(slot, data["slots"][data["plan"] == 1]), "Wrong second-solve slots")
                with np.load(metric.CACHE/(key+".npz"), allow_pickle=False) as f:
                    a = {s: f[s] for s in ("k", "index", "forecast")}
                check(all(digest(v) == meta["arrays"][s] for s, v in a.items()), "Changed inputs")
                batch = pairs(data, a)
                tables[key] = {s: digest(x) for s, x in batch.items()}
                items.append(batch)
            check(len(items) == 6, "Missing batches")
            rows = {s: np.concatenate([x[s] for x in items]) for s in items[0]}
            if label == "source":
                thresholds[str(w)] = float(np.quantile(rows["rms"], .1))
            by_weight[str(w)] = assess(rows, thresholds[str(w)])
        macro = {}
        for group in by_weight["0"]:
            macro[group] = {}
            for score in ("pair", "cosine", "mse", "median_ratio"):
                if all(score in row[group] for row in by_weight.values()):
                    macro[group][score] = {m: float(np.mean([g[group][score][m] for g in by_weight.values()]))
                                           for m in NAMES}
        results[label] = dict(weights=by_weight, macro=macro)
    return dict(results=results, thresholds=thresholds, hashes=tables, control=e1.sha256_file(plans.OUTPUT),
                parent=e1.sha256_file(metric.OUTPUT), code=e1.sha256_file(Path(__file__)),
                protocol=e1.sha256_file(PROTOCOL), scope="posthoc_same_episode_changes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = report()
    frames.save(OUTPUT, data, args.verify)
    print("Checked", len(data["hashes"]))
