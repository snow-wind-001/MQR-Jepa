"""Independently check scene folds, pixel thresholds and frozen patch readouts."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_scene_content as ref
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_reader as run

ARMS = ("fixed", "threshold", "balanced", "uniform", "random")


def thresholds(x: np.ndarray, y: np.ndarray, groups: np.ndarray, pilot: bool, cal: dict) -> list:
    """Recreate held-scene fits via unscaled normal equations, then histogram scores."""
    grid = np.arange(5, 91)/100.
    part = {k: i % 3 for i, k in enumerate(sorted(set(groups)))}
    ids = np.repeat([part[k] for k in groups], 512)
    counts = np.zeros((2, 2, 87), dtype=np.int64)
    for j in sorted(set(ids)):
        select = np.ones(len(x), bool) if pilot else ids != j
        w, b = ref.reference(x[select], y[select])
        for value, saved in ((w, cal[f"w{j}"]), (b, cal[f"b{j}"])):
            check(np.max(np.abs(value-saved)/(1+np.abs(saved))) < 1.e-7, "Different held-scene fit")
        idx = np.flatnonzero(ids == j)
        for start in range(0, len(idx), 8192):
            take = idx[start:start+8192]
            predictions = x[take].astype(float) @ w+b
            for k in (0, 1):
                sl = slice(k*49, k*49+49)
                target = y[take, sl] >= .5
                for pos in (0, 1):
                    counts[k, pos] += np.histogram(predictions[:, sl][target == pos],
                                                   bins=np.r_[-np.inf, grid, np.inf])[0]
    check(np.array_equal(cal["counts"], counts), "Different training-only histogram")
    result = []
    for k, (negative, positive) in enumerate(counts):
        rates = []
        for i in range(1, len(positive)):
            tp = positive[i:].sum()
            predicted = tp+negative[i:].sum()
            rates.append([tp/max(1, predicted), tp/positive.sum(), 2*tp/(predicted+positive.sum())])
        chosen = max(range(len(grid)), key=lambda i: rates[i][2])
        check(grid[chosen] == cal["cut"][k] and np.array_equal(rates, cal["rates"][k]), "Changed cut")
        result.append(dict(prevalence=float(positive.sum()/(positive.sum()+negative.sum())),
                           fixed=rates[40], threshold=rates[chosen], cut=float(grid[chosen])))
    return result


def schedule(y: np.ndarray, steps: int, balancing: bool) -> np.ndarray:
    generator = np.random.default_rng(182995)
    ix = generator.integers(0, len(y), size=(steps, 1024))
    if balancing:
        for j in range(2):
            pool = np.nonzero(y.reshape(-1, 2, 49)[:, j].max(-1) >= .5)[0]
            ix[:, 512+j*256:768+j*256] = pool[generator.integers(0, len(pool), size=(steps, 256))]
    return ix


def verify_fit(cfg: dict, book, saved: dict, models: dict, cal: dict) -> list:
    x = book.clips("fit", ("binary", "late", "random"))
    y = ref.tiles(x["binary"].reshape(-1, 2, 224, 28)).reshape(-1, 98)
    for arm, values in models.items():
        rows = schedule(y, cfg["steps"], arm != "uniform")
        check(digest(rows) == saved["schedules"][arm] and values["trace"].shape == (len(rows), 2)
              and all(np.isfinite(z).all() for z in values.values()), "Invalid schedule or training")
        z = x["random" if arm == "random" else "late"].reshape(-1, 192)
        check(np.allclose(z.mean(0, dtype=float), values["mean"], atol=1.e-6, rtol=1.e-6) and
              np.allclose(z.std(0, dtype=float).clip(1.e-6), values["scale"], atol=1.e-6, rtol=1.e-6),
              "Unexpected training standardization")
    return thresholds(x["late"].reshape(-1, 192), y, book.families("fit"), bool(cfg["pilot"]), cal)


def neural(z: np.ndarray, params: dict) -> np.ndarray:
    w = {k: torch.as_tensor(v, dtype=torch.double) for k, v in params.items()}
    x = (torch.as_tensor(z, dtype=torch.double)-w["mean"])/w["scale"]
    for i in range(0, 5, 2):
        x = torch.nn.functional.linear(x, w[f"hidden.{i}.weight"], w[f"hidden.{i}.bias"])
        x = x.sigmoid() if i == 4 else torch.nn.functional.silu(x)
    return x.numpy()


def panel(x: dict, out: dict, groups: np.ndarray, linear, cut: np.ndarray, models: dict) -> dict:
    labels, good = ref.truth(x)
    rows = {}
    bits = ref.tiles(x["binary"].reshape(-1, 2, 224, 28))
    for name in ARMS:
        raw = x["random" if name == "random" else "late"].reshape(-1, 256, 192)
        if name in ("fixed", "threshold"):
            scores = raw.astype(float) @ linear.weight + linear.bias
            if name == "threshold":
                scores = np.where(scores >= np.repeat(cut, 49), 1., 0.)
        else:
            scores = np.concatenate([neural(raw[j:j+16], models[name]) for j in range(0, len(raw), 16)])
        p, v = ref.decode(scores)
        gap = np.max(abs(p-out[name+"_values"]))
        check(gap < 1.e-9 and np.array_equal(v, out[name+"_valid"]), "Different region estimates")
        m, hits = ref.accuracy(labels, good, p, v)
        per_family = ref.group_average(hits, np.repeat(groups, 2))
        m.update(family_joint=float(per_family.mean()), family_hits=per_family.tolist(),
                 hits=int(hits.sum()), gap=float(gap), valid_labels=int(good.sum()),
                 agent=int(np.any(p[:, :2] != 0, axis=1).sum()),
                 object=int(np.any(p[:, 2:4] != 0, axis=1).sum()),
                 direction=int(np.any(p[:, 4:] != 0, axis=1).sum()),
                 delta=ref.increments(labels, p, good & v))
        if name == "fixed":
            a = scores[:, :, :49].reshape(len(p), -1)
            b = bits[:, :, :49].reshape(len(p), -1) >= .5
            m["peak_hits"] = int(b[np.arange(len(b)), a.argmax(1)].sum())
            m["below_cut"] = int((a.max(1) < .45).sum())
            m["peak_median"] = float(np.median(a.max(1)))
        rows[name] = m
    return rows


def main() -> None:
    args, gpu = run.data.video.options(), run.data.lewm.visual.setup()
    cfg, book, linear = run.source(args.pilot, gpu)
    root, cache = run.paths(args.pilot)
    saved = signed(root/"submitted.json")
    check(cfg == read(root/"design.json") and saved["design"] == sha(root/"design.json"), "Changed design")

    def recover(key: str) -> dict:
        return run.archive.retrieve(cache/(key+".npz"), saved["arrays"][key])

    cal = recover("cal")
    models = {k: recover(k) for k in ARMS[2:]}
    rates = verify_fit(cfg, book, saved, models, cal)
    reports = {}
    for part in ("calibration", "diagnostic"):
        x = book.clips(part, ("binary", "late", "random", "measured"))
        reports[part] = panel(x, recover(part), book.families(part), linear, cal["cut"], models)
        print("Rebuilt scene reader", part, flush=True)
    passed = all(v["balanced"]["joint"] >= .90 for v in reports.values())
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), training=rates, groups=reports,
                                     passed=passed), args.verify)


if __name__ == "__main__":
    main()
