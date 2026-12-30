"""Decompose real-video command sensitivity into two inputs of the same frozen readout."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_real as score
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read

run, fit, prior, e1 = score.run, score.fit, score.prior, score.e1
OUTPUT = run.BASE/"channels.json"
GROUPS = ("validation", "legacy", "original")
METHODS = ("frozen", run.PRIMARY)
CHANNELS = ("correct", "forecast", "command", "both")


def remap(starts: np.ndarray) -> np.ndarray:
    """Within original partitions, offset windows by the largest episode length in windows."""
    ids = starts[:, 0]
    out = np.full(len(ids), -1, dtype=int)
    for lo, hi in ((0, 80), (80, 104), (104, 122), (122, 136)):
        slots = np.flatnonzero((ids >= lo) & (ids < hi))
        if slots.size:
            shift = max(np.count_nonzero(ids[slots] == k) for k in range(lo, hi))
            out[slots] = slots[(np.arange(len(slots))-shift) % len(slots)]
    check(np.array_equal(np.sort(out), np.arange(len(out))) and (ids != ids[out]).all(),
          "Partition mismatch or no distinct negative")
    return out


def commands(src: dict) -> dict:
    """Check normalized inputs independently of the historical combined-set wrong_raw."""
    idx = remap(src["starts"])
    check(np.array_equal(idx, run.negative_indices(src["starts"])), "Unexpected command shuffle")
    mu, sigma = src["statistics"]
    x = src["raw"][:, 25:50]
    result = {"actual": x, "wrong": x[idx], "zero": np.zeros_like(x)}
    for name, rows in result.items():
        u = ((rows-mu)/sigma).reshape(len(idx), 5, 10).astype("f4")
        expected = (src["actions"][idx if name == "wrong" else np.arange(len(x)), 5:]
                    if name != "zero" else ((src["zero_raw"][:, 25:]-mu)/sigma).reshape(u.shape).astype("f4"))
        check(np.array_equal(u, expected), "Unpaired standardized commands")
    return result


def estimates(head, current: np.ndarray, actual: np.ndarray, changed: np.ndarray,
              positive: np.ndarray, negative: np.ndarray) -> dict:
    """Keep one calibration. Switch either the imagined displacement or the command columns."""
    x = score.ridge.design(current, actual, positive)
    y = score.ridge.design(current, changed, negative)
    z = x.copy()
    z[:, :, -2:] = y[:, :, -2:]
    w = y.copy()
    w[:, :, -2:] = x[:, :, -2:]
    return {key: head.predict(v) for key, v in zip(CHANNELS, (x, w, z, y), strict=True)}


def effects(ground: np.ndarray, predictions: dict) -> tuple[dict, float]:
    """Decompose a change in MSE and verify its affine identity per window, per horizon."""
    p = predictions
    err = {key: np.square(v-ground).mean(-1) for key, v in p.items()}
    base = err["correct"]
    df = p["forecast"]-p["correct"]
    dc = p["command"]-p["correct"]
    cross = 2*(df*dc).mean(-1)
    interaction = err["both"]-err["forecast"]-err["command"]+base
    worst = max(float(np.abs(p["both"]-p["correct"]-df-dc).max()), float(np.abs(cross-interaction).max()))
    check(worst < 1.e-8, "Readout is no longer affine or wrong cross-channel term")
    return dict(baseline=base, forecast=err["forecast"]-base, command=err["command"]-base,
                both=err["both"]-base, interaction=interaction), worst


def cell(src: dict, submitted: dict, checked: dict, label: str) -> dict:
    plans = {k: fit.retrieve(run.CACHE/f"{k}-{label}.npz", v["arrays"]) for k, v in submitted.items()}
    support, train = src["support"], plans["support"]
    inputs = {split: commands(d) for split, d in src.items()}
    rows = {g: {} for g in GROUPS}
    worst = 0.
    for method in METHODS:
        head, log = score.learn(method, support, train)
        check(log == checked["calibration"][method], "Changed fitted model")
        for name in run.NEGATIVES:
            for split in ("validation", "test"):
                d, q, u = src[split], plans[split], inputs[split]
                predictions = estimates(head, d["z"][:, 5], u["actual"], u[name],
                                        q[method][:, score.IDX], q[method+"_"+name][:, score.IDX])
                changes, tol = effects(d["z"][:, prior.TARGET], predictions)
                worst = max(worst, tol)
                for group, keep in run.regimes(d).items():
                    v = checked["groups"][group]["visual"]
                    record = {k: prior.by_episode(values[keep], d["starts"][keep, 0])
                              for k, values in changes.items()}
                    base = record["baseline"]
                    check(np.allclose(base, v["fit_"+method]["mse"], atol=1.e-11, rtol=0.)
                          and np.allclose(base+record["both"], v["fit_"+method+"_"+name]["mse"],
                                          atol=1.e-11, rtol=0.), "Different end cells")
                    rows[group][method+"_"+name] = {k: x.tolist() for k, x in record.items()}
    return dict(groups=rows, maximum=worst,
                normalized_sources={k: digest(remap(d["starts"])) for k, d in src.items()})


def aggregate(parts: list[dict], previous: list[dict], name: str) -> dict:
    cells = [r["groups"][name] for r in parts]
    prior_groups = [r["groups"][name] for r in previous]
    episodes = prior_groups[0]["episodes"]
    check(len(parts) == len(previous) in (3, 6) and all(p["episodes"] == episodes for p in prior_groups),
          "Different recording units")
    contrasts = {}
    for key, metrics in cells[0].items():
        result = {}
        for metric in metrics:
            values = np.mean([c[key][metric] for c in cells], 0)
            result[metric] = dict(average=values.mean(0).tolist(), final=score.paired(values[:, -1]))
        contrasts[key] = result

    def mse(method: str) -> np.ndarray:
        return np.mean([p["visual"][method]["mse"] for p in prior_groups], 0)[:, -1]

    def action(method: str, metric: str) -> np.ndarray:
        return np.mean([p["action"][method][metric] for p in prior_groups], 0)

    ref = run.PRIMARY
    extra = {k: score.paired(mse(k)-mse(ref)) for k in ("hold", "mean", "frozen", "recent", "no_history")}
    for m in METHODS:
        for neg in run.NEGATIVES:
            key = m+"_"+neg
            extra[key] = score.paired(mse(key)-mse(m))
    for metric in ("step_mse", "tail_mse", "command_mse"):
        for m in ("zero", "frozen", "no_history", "recent"):
            extra[m+"_"+metric] = score.paired(action(m, metric)-action(ref, metric))
    return dict(episodes=episodes, changes=contrasts, other_differences=extra)


def audit(verify: bool) -> None:
    reference, submissions = score.inventory()
    data = read(score.OUT)
    sources = (score.OUT, run.OUT, Path(__file__), Path(score.__file__),
               ROOT/"analysis/mqr_jepa_predictor_real_channels_protocol.md")
    code = {p.name: e1.sha256_file(p) for p in sources}
    check(data["submitted"] == e1.sha256_file(run.OUT)
          and all(e1.sha256_file(ROOT/k) == v for k, v in data["programs"].items()), "Changed score file")
    reports = {}
    for view in run.VIEWS:
        for seed in TRAIN:
            label = f"{view}-s{seed}"
            src = run.load(os.environ["CUDA_VISIBLE_DEVICES"], view, seed, reference)
            reports[label] = cell(src, submissions[label], data["panels"][label], label)
    summary = {}
    for view in ("both", *run.VIEWS):
        keys = [k for k in reports if view == "both" or k.startswith(view+"-")]
        summary[view] = {g: aggregate([reports[k] for k in keys], [data["panels"][k] for k in keys], g)
                         for g in GROUPS}
    check(code == {p.name: e1.sha256_file(p) for p in sources}, "Changed inputs")
    run.signed.frames.save(OUTPUT, dict(code=code, panels=reports, summary=summary), verify)
    print("Verified UR5 channel contrasts", len(reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
