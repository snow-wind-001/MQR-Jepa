"""Post-hoc decomposition of mixed-stream prediction error, with a fixed-gain control.

Use the first twelve batches within each weight and horizon for the scalar fit.
No future rows, hidden conditions or survival-to-25 information enter the fit.
The restricted cohort is formed only for scoring already issued predictions.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_conditioning import initial_blocks
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_response import reference_directions
from analysis.mqr_jepa_intact_stream_audit import array
from experiments.mqr_jepa_intact_eval import sha256_file, write_json

CUT = 12
PAUSED = ("static", "paused_longitudinal", "paused_ring")
ARMS = ("frozen", *PAUSED, "longitudinal", "ring", "swap", "sum", "ema")
HORIZONS = (1, 3, 5)


def fixed_scale(x: np.ndarray, error: np.ndarray) -> float:
    """Fit the bounded scalar on [N,D] displacement and prediction residual."""
    check(x.shape == error.shape and x.ndim == 2 and np.isfinite(x).all()
          and np.isfinite(error).all(), "Invalid calibration tensors")
    energy = float(np.square(x).sum())
    return float(np.clip(np.sum(x*error)/max(1.05*energy, 1e-12), -.5, .5))


def vectors(row: dict, measurement: dict, horizon: int) -> tuple[np.ndarray, ...]:
    """Return original prediction, actual, displacement and observed row indices."""
    trace = row["rollout"]["trace"]
    block = unpack(trace["identity_latents"][0], len(row["starts"]))
    ids = np.flatnonzero(np.asarray(trace["live_steps"]) >= 5*horizon)
    p = block[ids, horizon+1]
    log = measurement["measurements"].get(str(5*horizon))
    check((log is None and not len(ids)) or (log is not None and log["live"] == ids.tolist()),
          "Available samples changed")
    target = array(log["embedding"]).astype(np.float64) if len(ids) else np.empty_like(p)
    n = len(row["starts"])
    commands = initial_blocks({"n_eval":n, "trace":trace, "task":"tworoom"})
    stats = np.array(trace["primitive_mean_scale"])
    check(digest(stats) == trace["action_statistics_sha256"], "Wrong scale")
    physical = commands[:, :horizon].reshape(n, horizon, 5, 2)*stats[1]+stats[0]
    path = np.concatenate((block[:, :1], block[:, 2:horizon+2]), axis=1)
    lateral = reference_directions(path, physical, "ring")[ids]
    check(p.shape == target.shape and row["starts"] == measurement["starts"]
          and row["batch"] == measurement["batch"], "Different replay order")
    return p, target, p-block[ids, 0], lateral, ids


def score(rows: list[dict], observed: list[dict], horizon: int, submitted: list[dict]) -> dict:
    """Fit a single frozen coefficient on the prefix and evaluate its future."""
    check(len(rows) == len(observed) == len(submitted) == 28, "Incomplete stream")
    history = set()
    prefix_x, prefix_error, samples = [], [], []
    moments = np.zeros(4)
    for b, (raw, measured, online) in enumerate(zip(rows, observed, submitted, strict=True)):
        check(raw["batch"] == online["batch"] == b and online["condition"] == raw["hidden"],
              "Wrong batch or label")
        episodes = {s[0] for s in raw["starts"]}
        check(len(episodes) == len(raw["starts"]) == 24 and not history.intersection(episodes),
              "Repeated trajectory")
        history.update(episodes)
        if b == CUT:
            scale = fixed_scale(np.vstack(prefix_x), np.vstack(prefix_error))
            a, b2, c, d = moments
            along = float(np.clip(a/max(1.05*b2, 1e-12), -.5, .5))
            transverse = float(np.clip(c/max(d+.05*b2, 1e-12), -1., 1.))
            check(abs(online["before"]["longitudinal"]-along) < 1e-9
                  and abs(online["before"]["ring"]-transverse) < 1e-9,
                  "Paused fit differs from the last pre-test state")
        p, target, x, lateral, idx = vectors(raw, measured, horizon)
        check(idx.tolist() == online["live"], "Mismatched online cohort")
        if b < CUT:
            prefix_x.append(x)
            prefix_error.append(target-p)
            if len(idx):
                moments *= .5
                moments += [np.sum(x*(target-p)), np.sum(x*x),
                            np.sum(lateral*(target-p)), np.sum(lateral*lateral)]
        err = online["squared_errors"]
        for k, coeff in (("frozen", 0.), ("longitudinal", online["before"]["longitudinal"])):
            expected = np.square(p + coeff*x - target).mean(1)
            check(np.allclose(expected, err[k], atol=1e-10, rtol=1e-10), "Changed submitted errors")
        if b >= CUT:
            paused = p + along*x
            err = {**err, "static":np.square(p + scale*x - target).mean(1).tolist(),
                   "paused_longitudinal":np.square(paused-target).mean(1).tolist(),
                   "paused_ring":np.square(paused+transverse*lateral-target).mean(1).tolist()}
            if b == CUT:
                for k in ("longitudinal", "ring"):
                    check(np.allclose(err["paused_"+k], err[k], rtol=1e-10, atol=1e-10),
                          "First future predictions must agree")
        lives = raw["rollout"]["trace"]["live_steps"]
        for j, slot in enumerate(idx.tolist()):
            samples.append({"batch":b, "slot":slot, "nominal":raw["hidden"] == "nominal",
                            "boundary":online["part"] == "boundary", "common":lives[slot] >= 25,
                            "mse":{k:err[k][j] for k in ARMS if k in err}})
    return {"scale":{"equal":scale, "longitudinal":along, "transverse":transverse},
            "n_calibration":sum(map(len, prefix_x)), "rows":samples}


def aggregate(rows: list[dict], future: bool) -> dict:
    """Compare arms using exactly the same scored rows, including ties."""
    selected = [r for r in rows if not future or r["batch"] >= CUT]
    keys = ARMS if future else tuple(k for k in ARMS if k not in PAUSED)
    out = {}
    for name, domain in (("all", None), ("nominal", True), ("shift", False)):
        group = [r for r in selected if domain is None or r["nominal"] == domain]
        for stage, change in (("", None), ("_switch", True), ("_other", False)):
            part = [r for r in group if change is None or r["boundary"] == change]
            errors = {k:np.array([v["mse"][k] for v in part]) for k in keys}
            out[name+stage] = {"n":len(part),
                               "mse":{k:float(v.mean()) if len(part) else None for k,v in errors.items()}}
    return out


def panels(groups: dict) -> dict:
    result = {}
    for h in map(str, HORIZONS):
        rows = [item for value in groups.values() for item in value[h]["rows"]]
        common = [r for r in rows if r["common"]]
        result[h] = {"full":aggregate(rows, False), "future":aggregate(rows, True),
                     "common":aggregate(common, False), "future_common":aggregate(common, True)}
    return result


def collect(stream: Path, targets: Path) -> dict:
    report = read(targets/"response.json")
    check(report["scope"] == "development_replay_no_control" and report["task"] == "tworoom"
          and report["config"] == {"retention":.5, "ridge":.05}, "Incorrect response study")
    groups, sources = {}, {}
    for seed in map(str, TRAIN):
        path = targets/f"identity-{seed}.json"
        replay = read(path)
        source = stream/f'{report["task"]}-s{seed}-identity.json'
        check(sha256_file(path) == report["observations"][path.name]
              and sha256_file(source) == replay["identity_sha256"], "Source changed")
        raw = read(source)
        check(not replay["smoke"] and replay["seed"] == raw["train_seed"] == int(seed), "Wrong checkpoint")
        sources.update({path.name:sha256_file(path), source.name:sha256_file(source)})
        part = {h:score(raw["rows"], replay["rows"], int(h), report["by_weight"][seed][h]["records"])
                for h in map(str, HORIZONS)}
        common = [[(r["batch"], r["slot"]) for r in value["rows"] if r["common"]] for value in part.values()]
        check(common[0] == common[1] == common[2], "Unequal common cohorts")
        groups[seed] = part
    summary = panels(groups)
    for h, group in summary.items():
        total = group["full"]["all"]
        prefix = sum(v[h]["n_calibration"] for v in groups.values())
        orig = report["aggregate"][h]["full"]
        check(total["n"] == orig["n_observed"] == group["future"]["all"]["n"] + prefix
              and all(abs(orig["mse"][k]-v) < 1e-10 for k,v in total["mse"].items()),
              "Failed to reconstruct original aggregate")
    return {"scope":"post_hoc_no_control", "first_test_batch":CUT, "aggregate":summary,
            "by_weight":{k:{"scale":{h:row["scale"] for h,row in v.items()},
                            "calibration_n":{h:row["n_calibration"] for h,row in v.items()},
                            "panels":panels({k:v})} for k,v in groups.items()},
            "sources":{**sources, "response.json":sha256_file(targets/"response.json"),
                       Path(__file__).name:sha256_file(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = collect(args.stream, args.targets)
    out = args.targets/"shrinkage.json"
    if out.exists() or args.verify:
        check(result == read(out), "Different time split or predictions")
    else:
        write_json(out, result)
    for h, group in result["aggregate"].items():
        for part in ("full", "future", "future_common"):
            for cond in ("all", "nominal", "nominal_switch", "nominal_other", "shift"):
                measure = group[part][cond]
                print(h, part, cond, measure["n"], *(f"{v:.6f}" for v in measure["mse"].values()))


if __name__ == "__main__":
    main()
