"""Test whether actual JEPA residuals add information beyond apparent goal distance.

Only previously completed development records enter this post hoc diagnostic.
No outcome or fitted risk estimator is passed back to a controller.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, paired, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_progress import plane, turn
from experiments.mqr_jepa_intact_eval import sha256_file, write_json

BASE = ROOT/"analysis/results/mqr_jepa_v4/route_a/e1_development"
INPUTS = {"selection": "pusht-progress-six/summary.json", "temporal": "pusht-temporal/temporal_summary.json",
          "mesa": "reacher-control/camera_control.json", "nvidia": "reacher-native/native_control.json"}
OUTPUT = BASE/"goal_residual.json"
DIMENSIONS = ("remaining", "initial", "innovation", "forecast_to_goal", "cosine")


def norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x))


def cosine(x: np.ndarray, y: np.ndarray) -> float | None:
    scale = norm(x)*norm(y)
    return float(np.clip((x@y)/scale, -1., 1.)) if scale > 1.e-12 else None


def geometry(first: np.ndarray, now: np.ndarray, goal: np.ndarray) -> tuple[dict, np.ndarray]:
    """Recompute one first replan intent, before applying the progress gate."""
    check(first.shape == (7, len(goal)) and goal.ndim == 1 and now.shape == goal.shape
          and all(np.isfinite(x).all() for x in (first, now, goal))
          and np.allclose(first[1], goal, rtol=1.e-4, atol=1.e-4), "Unpaired path or goal")
    cfg = dict(mode="progress_ring", gain=.5, harmonic=.75, max_angle=1.05)
    error, remaining = now-first[-1], goal-now
    check(np.allclose(error+remaining, goal-first[-1], rtol=1.e-12, atol=1.e-12), "Invalid decomposition")
    initial = norm(goal-first[0])
    result = dict(initial=initial, remaining=norm(remaining), innovation=norm(error),
                  forecast_to_goal=norm(goal-first[-1]), cosine=cosine(error, -remaining),
                  gate=initial > 1.e-6 and norm(remaining) > .8*initial,
                  mismatch_ratio=norm(goal-first[-1])/max(norm(error), 1.e-12))
    line = first.copy()
    line[2:] = np.linspace(first[0], goal, 6)[1:]
    variants = {"factual": (first, now), "goal_error": (first, first[-1]-remaining), "goal_line": (line, now)}
    proposals = {}
    for name, (path, endpoint) in variants.items():
        theta, u, v = plane(path, endpoint, cfg)
        proposals[name] = turn(remaining, -theta, u, v) - remaining
    ref = proposals["factual"]
    result["intent_change"] = norm(ref)
    for key in ("goal_error", "goal_line"):
        x = proposals[key]
        result[key] = dict(cosine=cosine(x, ref), delta=norm(x-ref), relative=norm(x-ref)/max(norm(ref), 1.e-12))
    return result, remaining+ref if result["gate"] else remaining


def load(tag: str) -> dict:
    parent = BASE/INPUTS[tag]
    obj = read(parent)
    summary = obj.get("inputs", obj)
    task, = summary["tasks"]
    mode = "progress_ring" if task == "pusht" else "raw_ring"
    check(summary["train_seeds"] == list(TRAIN) and summary["split"] == "dev"
          and summary["n_eval"] == 100 and summary["actuator"] == "nominal", "Invalid reference group")
    output, episodes = [], set()
    total = 0
    for w, d in product(TRAIN, summary["eval_seeds"]):
        rows = []
        for k in ("direct", "identity", mode):
            path = parent.parent/f"dev-{task}-s{w}-e{d}-{k}.json"
            check(sha256_file(path) == summary["file_sha256"][path.name], "Changed source file")
            rows.append(read(path))
        direct, identity, active = rows
        paired(direct, identity)
        paired(direct, active)
        total += direct["n_eval"]
        episodes.update(e for e, t in direct["starts"])
        a = identity["trace"]
        if len(a["solver_calls"]) == 1:
            continue
        slots = a["solver_calls"][1]["slots"]
        first = unpack(a["identity_latents"][0], direct["n_eval"])[slots]
        second = unpack(a["identity_latents"][1], len(slots))
        plan = active["trace"]["plans"][1]
        check(plan["slots"] == slots, "Replanning order changed")
        for j, i in enumerate(slots):
            record, intention = geometry(first[j], second[j, 0], second[j, 1])
            check(plan["admitted"][j] == plan["eligible"][j] == record["gate"]
                  and np.allclose(intention, plan["rotation_trace"][0][1][j], atol=1.e-5, rtol=2.e-5),
                  "Could not reproduce actual goal intervention")
            output.append(dict(record, seed=w, draw=d, slot=i, start=direct["starts"][i],
                               direct=direct["episode_successes"][i], ring=active["episode_successes"][i]))
    check(len(output) == summary["comparisons"][mode]["counts"]["replanned"] and
          len(episodes)*3 == total and all(v["gate"] or v["direct"] == v["ring"] for v in output),
          "Unreconciled denominator")
    return dict(parent=sha256_file(parent), episodes=sorted(episodes), rows=output, total=total)


def auc(values: np.ndarray, y: np.ndarray) -> float | None:
    """Paired ties contribute one half. A one-class sample has no ROC area."""
    check(y.shape == values.shape and y.ndim == 1 and np.isin(y, [0, 1]).all() and np.isfinite(values).all(),
          "Invalid rank data")
    if len(np.unique(y)) < 2:
        return None
    gap = values[y == 1, None]-values[y == 0]
    return float(((gap > 0)+.5*(gap == 0)).mean())


def summary(rows: list) -> dict:
    """Describe every survivor in the indicated stratum, including inactive interventions."""
    if not rows:
        return dict(n=0)
    y = np.array([1-r["direct"] for r in rows])
    diff = np.array([r["ring"]-r["direct"] for r in rows])
    def median(seq):
        a = [x for x in seq if x is not None]
        return float(np.median(a)) if a else None
    return dict(n=len(y), sources=len({r["start"][0] for r in rows}), direct_fail=int(y.sum()),
                rescued=int((diff > 0).sum()), harmed=int((diff < 0).sum()),
                harm_sources=len({r["start"][0] for r in rows if r["ring"] < r["direct"]}),
                auc={k: auc(np.array([r[k] for r in rows]), y) for k in DIMENSIONS[:-1]},
                median={k: median(r[k] for r in rows) for k in (*DIMENSIONS, "mismatch_ratio", "intent_change")},
                alternatives={k: {v: median(r[k][v] for r in rows) for v in ("cosine", "relative", "delta")}
                              for k in ("goal_error", "goal_line")})


def predictors(rows: list) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([[v[k] for k in DIMENSIONS] for v in rows], dtype=np.float64)
    check(np.isfinite(x).all(), "Unidentified angle, do not drop samples")
    x[:, :4] = np.log1p(x[:, :4]/np.sqrt(192))
    return x, np.array([1-r["direct"] for r in rows])


def fit(x: np.ndarray, y: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, dict]:
    """Ridge-logistic regression by Newton's method, no intercept penalty."""
    check(x.ndim == test.ndim == 2 and x.shape[1] == test.shape[1] and y.shape == (len(x),)
          and set(np.unique(y)) == {0, 1} and np.isfinite(x).all() and np.isfinite(test).all(), "Invalid data")
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 1.e-12, sd, 1.)
    a = np.column_stack([np.ones(len(x)), (x-mu)/sd])
    b = np.column_stack([np.ones(len(test)), (test-mu)/sd])
    w = np.zeros(a.shape[1])
    penalty = np.eye(len(w))
    penalty[0, 0] = 0.
    for _ in range(64):
        p = np.exp(-np.logaddexp(0., -a@w))
        grad = a.T@(p-y) + penalty@w
        if np.max(np.abs(grad)) < 1.e-9:
            break
        w -= np.linalg.solve(a.T@((p*(1.-p))[:, None]*a) + penalty, grad)
    else:
        raise RuntimeError("Risk diagnostic did not converge")
    return np.exp(-np.logaddexp(0., -b@w)), dict(w=w.tolist(), mean=mu.tolist(), sd=sd.tolist())


def evaluate(calibration: dict, test: dict) -> dict:
    """Train per weight on source-disjoint completed examples only."""
    check(set(calibration["episodes"]).isdisjoint(test["episodes"]), "Overlapping calibration episodes")
    models, rows = {}, []
    for w in TRAIN:
        x, y = predictors([v for v in calibration["rows"] if v["seed"] == w])
        target = [v for v in test["rows"] if v["seed"] == w]
        z, actual = predictors(target)
        predictions = {}
        models[str(w)] = {}
        for width in (1, 2, 3, 5):
            key = DIMENSIONS[width-1] if width != 5 else "full"
            p, coef = fit(x[:, :width], y, z[:, :width])
            models[str(w)][key] = coef
            predictions[key] = p
        for j, v in enumerate(target):
            rows.append(dict(seed=w, start=v["start"], failed=int(actual[j]),
                             probabilities={k: float(p[j]) for k, p in predictions.items()}))
    def score(items):
        y = np.array([v["failed"] for v in items])
        report = {}
        for k in items[0]["probabilities"]:
            p = np.array([v["probabilities"][k] for v in items])
            report[k] = dict(brier=float(np.mean((p-y)**2)), auc=auc(p, y))
        return report
    return dict(parameters=models, rows=rows, scores=score(rows),
                by_weight={str(w): score([r for r in rows if r["seed"] == w]) for w in TRAIN})


def report() -> dict:
    panels = {k: load(k) for k in INPUTS}
    for item in panels.values():
        rows = item["rows"]
        item["summary"] = {k: summary(group) for k, group in (
            ("all", rows), ("open", [v for v in rows if v["gate"]]), ("closed", [v for v in rows if not v["gate"]]))}
        item["by_seed"] = {str(w): summary([r for r in rows if r["seed"] == w]) for w in TRAIN}
    return dict(scope="posthoc_development_prediction_only", panels=panels,
                scores={test: evaluate(panels[source], panels[test]) for source, test in
                        (("selection", "temporal"), ("temporal", "selection"))},
                sources={p.name: sha256_file(p) for p in (Path(__file__), Path(__file__).with_name(
                    "mqr_jepa_goal_residual_protocol.md"), ROOT/"analysis/mqr_jepa_intact_progress.py")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = report()
    if args.verify or OUTPUT.exists():
        check(read(OUTPUT) == data, "Changed geometry or conditional prediction")
    else:
        write_json(OUTPUT, data)
    for tag, info in data["panels"].items():
        print(tag, info["summary"]["open"])
    for tag, info in data["scores"].items():
        print("Test", tag, info["scores"])
