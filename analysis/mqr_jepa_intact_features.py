"""Representation and motion diagnostics on a zero-intervention E1 replay.

Compute separately per task, checkpoint and evaluation draw. The expert goal
image and the actual post-action observation are different variables. The latter
is only observed for slots still active at the second solve.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, digest, paired, read


def unpack(blob: dict, expected_rows: int) -> np.ndarray:
    buf = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    check(blob["dtype"] == "<f4" and len(blob["shape"]) == 3
          and blob["shape"][:2] == [expected_rows, 7], "Malformed identity latent log")
    x = np.frombuffer(buf, dtype=np.float32).reshape(blob["shape"])
    check(digest(x) == blob["sha256"] and np.isfinite(x).all(), "Invalid latent digest")
    return x.astype(np.float64)


def spectrum(x: np.ndarray) -> dict:
    """Entropy rank of the centered covariance spectrum and a separate scale statistic."""
    check(x.ndim == 2 and min(x.shape) > 0 and np.isfinite(x).all(), "Invalid feature rows")
    n, d = x.shape
    z = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    s = np.linalg.svd(z, compute_uv=False)
    power = np.square(s)
    total = float(power.sum())
    p = power[power > 0] / total if total > 0. else np.array([])
    ceiling = min(n-1, d)
    rank = float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.
    return {"rows": n, "width": d, "rank_ceiling": ceiling, "rank": rank,
            "rank_fraction": rank/ceiling if ceiling else None, "centered_rms": (total/(n*d))**.5,
            "leading_fraction": float(p[0]) if len(p) else None}


def motion(expected: np.ndarray, observed: np.ndarray, episodes: np.ndarray) -> dict:
    """Compare paired and all cross-episode forecast increments. No model calls."""
    check(observed.shape == expected.shape and expected.ndim == 2 and len(episodes) == len(observed),
          "Mismatched actual and predicted changes")
    def mse(a):
        return float(np.square(a).mean())
    error = mse(expected - observed)
    persistence = mse(observed)
    # All other episodes in the same draw form the mismatched forecast baseline.
    # Weight each actual sample equally regardless of the size of its episode group.
    selection = episodes[:, None] != episodes[None, :]
    shuffled = None
    if selection.any():
        errs = np.square(observed[:, None] - expected[None, :]).mean(2)
        shuffled = float(((errs * selection).sum(1) / selection.sum(1)).mean())
    return {"rows": len(expected), "observed_step_mse": persistence,
            "predicted_step_mse": mse(expected), "forecast_mse": error, "cross_episode_mse": shuffled,
            "vs_persistence": error/persistence if persistence > 1e-15 else None,
            "vs_cross_episode": error/shuffled if shuffled and shuffled > 1e-15 else None}


def inspect_identity(direct: dict, identity: dict) -> dict:
    check(identity["mode"] == "identity", "Need a zero-intervention policy")
    paired(direct, identity)
    trace = identity["trace"]
    plans = trace["plans"]
    values = trace["identity_latents"]
    check(len(values) == len(plans) and len(values) in (1, 2), "Unexpected number of replans")
    first = unpack(values[0], identity["n_eval"])
    z0, goal, pred = first[:, 0], first[:, 1], first[:, -1]
    panel = {"initial": spectrum(z0), "goal": spectrum(goal), "goal_delta": spectrum(goal-z0),
             "imagined_delta": spectrum(pred-z0), "motion": None, "replanned": 0}
    if len(values) == 1:
        return panel
    slots = np.array(plans[1]["slots"])
    follow = unpack(values[1], len(slots))
    goal_error = np.linalg.norm(follow[:, 1] - goal[slots], axis=1)
    goal_scale = np.maximum(np.linalg.norm(goal[slots], axis=1), 1.)
    check(np.all(goal_error <= 1e-4 * goal_scale), "Goal changed between plans or slot mismatch")
    start, actual = z0[slots], follow[:, 0]
    predicted = pred[slots]
    for k, arr in (("endpoint_mse", actual-predicted), ("persistence_mse", actual-start)):
        check(np.allclose(plans[1][k], np.square(arr).mean(1), rtol=2e-5, atol=1e-7),
              "Forecasts or environment slots do not align")
    ids = np.array([r[0] for r in identity["starts"]])[slots]
    panel.update(replanned=len(slots), max_relative_goal_error=float((goal_error/goal_scale).max()),
                 actual_delta=spectrum(actual-start),
                 matched_initial=spectrum(start), matched_imagined_delta=spectrum(predicted-start),
                 motion=motion(predicted-start, actual-start, ids))
    return panel


def report(folder: Path) -> dict:
    """Keep draws separate to avoid inflating sample size with repeated starts or basis changes."""
    check(audit(folder) == read(folder / "summary.json"), "Complete the paired-action audit first")
    rows = {}
    for path in sorted(folder.glob("*-s*-e*-identity.json")):
        identity = read(path)
        prefix = path.name.removesuffix("-identity.json")
        direct = read(path.with_name(prefix + "-direct.json"))
        rows[prefix] = inspect_identity(direct, identity)
    check(len(rows) > 0, "No identity logs")
    return {"paired_e1_cells": len(rows), "by_draw": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    results = report(args.folder)
    path = args.folder / "representations.json"
    if args.verify or path.exists():
        check(read(path) == results, "E1 representation results differ")
    else:
        path.write_text(json.dumps(results, allow_nan=False, sort_keys=True, indent=2) + "\n")
    print("Audited", results["paired_e1_cells"], "identity feature logs")


if __name__ == "__main__":
    main()
