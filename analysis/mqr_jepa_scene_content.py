"""Refit unstandardized normal equations and score PushT spatial content by scene."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_region_union as labels
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_content as run

LAYERS = ("early", "middle", "late", "random")


def tiles(bits: np.ndarray) -> np.ndarray:
    """Enumerate subcell offsets in the original image coordinates."""
    n = len(bits)
    frames = np.unpackbits(bits, axis=-1)
    cells = sum(frames[:, :, i::2, j::2].astype(np.float32)*.25 for i in range(2) for j in range(2))
    return np.stack([cells[:, k, i::7, j::7] for k in (0, 1)
                     for i in range(7) for j in range(7)], axis=-1).reshape(n, 256, 98)


def reference(a: np.ndarray, b: np.ndarray) -> tuple:
    """Solve the centered data problem with a column-specific diagonal penalty."""
    x, y = a.reshape(-1, 192), b.reshape(-1, b.shape[-1])
    check(len(x) == len(y) > 1, "Wrong dimensions")
    mu, center = (np.mean(q, axis=0, dtype=float) for q in (x, y))
    h = np.zeros((192, 192))
    xy = np.zeros((192, len(center)))
    for i in range(0, len(x), 4096):
        b = x[i:i+4096]-mu
        h += b.T @ b
        xy += b.T @ (y[i:i+4096]-center)
    w = np.linalg.solve(h+.01*np.diag(np.maximum(h.diagonal(), len(x)*1.e-20)), xy)
    return w, center-mu @ w


def truth(x: dict) -> tuple:
    m = x["measured"][:, ::5].reshape(-1, 2, 9)
    return (np.c_[m[:, 0, :2], m[:, 1, :2], m[:, 1, 4:6]],
            (m[:, 0, 7] == 1) & (m[:, 1, 7] == 1) & (m[:, 1, 8] == 1))


def rebuild(x: dict, heads: dict) -> float:
    y = tiles(x["binary"].reshape(-1, 2, 224, 28))
    p, good = truth(x)
    gaps = []
    for k in (*LAYERS, "global"):
        inputs = (x["z"][:, ::5].reshape(-1, 192)[good], p[good]) if k == "global" else (x[k], y)
        w, offset = reference(*inputs)
        for a, b in ((w, heads[k+"_weight"]), (offset, heads[k+"_bias"])):
            gaps.append(float(np.max(abs(a-b)/(1+abs(b)))))
    check(max(gaps) < 1.e-7, "Refitted probes differ")
    return max(gaps)


def decode(blocks: np.ndarray) -> tuple:
    """Rebuild 224x224 masks and compute direction with real polynomials."""
    result, valid = [], []
    for row in blocks:
        images = np.empty((2, 112, 112), dtype=bool)
        for i in range(98):
            images[i//49, (i//7) % 7::7, i % 7::7] = row[:, i].reshape(16, 16) >= .45
        p, o = [labels.moments(labels.mask(image.repeat(2, 0).repeat(2, 1))) for image in images]
        result.append(np.r_[p[:2], o[:2], o[4:6]])
        valid.append(p[7] == o[7] == o[8] == 1)
    return np.stack(result), np.asarray(valid)


def verify(x: dict, heads: dict, outputs: dict) -> float:
    worst = 0.
    for k in (*LAYERS, "global", "rollout"):
        if k in LAYERS:
            z = x[k].reshape(-1, 256, 192)
            maps = z.astype(float) @ heads[k+"_weight"]+heads[k+"_bias"]
            p, ok = decode(maps)
        else:
            z = x["z"][:, ::5].reshape(-1, 192) if k == "global" else x["prediction"][:, 0, 4]
            p = z.astype(float) @ heads["global_weight"]+heads["global_bias"]
            r = np.hypot(*p[:, 4:].T)
            ok = r > 1.e-12
            p[:, 4:] /= np.maximum(1.e-12, r[:, None])
        check(np.array_equal(ok, outputs[k+"_valid"]), "Different predicted visibility")
        worst = max(worst, float(abs(outputs[k+"_values"]-p).max()))
    check(worst < 1.e-9, "Direction or position differs")
    return worst


def rank(x: np.ndarray) -> float:
    c = x.astype(float)-x.mean(0, dtype=float)
    e = np.linalg.eigvalsh(c.T @ c).clip(0.)
    if e.sum() <= 1.e-20:
        return 0.
    p = e[e > 0.]/e.sum()
    return float(np.exp(-p@np.log(p)))


def group_average(y: np.ndarray, family: np.ndarray) -> np.ndarray:
    if family.ndim != 1 or not len(y) or len(y) != len(family) or not np.isfinite(y).all():
        raise ValueError("Invalid or empty paired panel")
    return np.array([y[family == key].mean() for key in np.unique(family)])


def accuracy(y: np.ndarray, expected: np.ndarray, p: np.ndarray, visible: np.ndarray) -> tuple:
    if (p.shape != y.shape or p.shape != (len(p), 6) or visible.shape != expected.shape
            or visible.shape != (len(y),) or not np.isfinite(p).all() or not np.isfinite(y).all()):
        raise ValueError("Missing or invalid predictions")
    good = expected & visible
    dist = np.linalg.norm(y[:, :4]-p[:, :4], axis=1)
    angle = np.arccos(np.sum(y[:, 4:]*p[:, 4:], axis=1).clip(-1., 1.))
    hit = good & (dist < 8.75) & (angle < np.pi/9.)
    metrics = dict(joint=float(hit.mean()), n=len(y), valid=int(good.sum()),
                   pos=float(dist[good].mean()) if good.any() else None,
                   radians=float(angle[good].mean()) if good.any() else None)
    return metrics, hit


def increments(y: np.ndarray, p: np.ndarray, valid: np.ndarray) -> dict:
    a, b = [np.diff(x.reshape(-1, 2, 6), axis=1)[:, 0] for x in (y, p)]
    valid = valid.reshape(-1, 2).all(1)
    d = np.linalg.norm(a[:, 2:4], axis=1)
    result = {}
    for name, subset in (("all", valid), ("moving", valid & (d > 2)), ("still", valid & (d <= 2))):
        row = dict(count=int(subset.sum()))
        for key, j in (("agent", 0), ("object", 2), ("angle", 4)):
            x, z = (v[subset, j:j+2] for v in (a, b))
            den = (x*x).sum()
            row[key] = float(np.square(x-z).sum()/den) if den > 1.e-16 else None
        result[name] = row
    return result


def metrics(x: dict, outputs: dict, families: np.ndarray) -> dict:
    y, visible = truth(x)
    n = len(np.unique(families))
    samples = np.random.default_rng(217727).integers(n, size=(10000, n))
    by_family, all_metrics = {}, {}
    for k in (*LAYERS, "global", "rollout"):
        p, v = outputs[k+"_values"], outputs[k+"_valid"]
        if k == "rollout":
            m, hit = accuracy(y[1::2], visible[1::2], p, v)
            f = families
        else:
            m, hit = accuracy(y, visible, p, v)
            m["delta"] = increments(y, p, visible & v)
            m["last"] = float(hit[1::2].mean())
            f = np.repeat(families, 2)
        by_family[k] = group_average(hit, f)
        m["family_joint"] = float(by_family[k].mean())
        m["family_hits"] = by_family[k].tolist()
        m["pose_rank"] = rank(p[v]) if v.any() else 0.
        all_metrics[k] = m
    for k, value in by_family.items():
        if k == "rollout":
            continue
        diffs = by_family["late"]-value
        all_metrics[k]["late_minus"] = np.quantile(diffs[samples].mean(1), [.025, .975]).tolist()
    z = x["z"]
    ranks = dict(global_first=rank(z[:, 0]), global_last=rank(z[:, 5]),
                 forecast=rank(x["prediction"][:, 0, -1]), true_change=rank(z[:, 5]-z[:, 0]),
                 forecast_change=rank(x["prediction"][:, 0, -1]-z[:, 0]))
    for k in LAYERS:
        pooled = x[k].mean(2, dtype=float)
        ranks[k+"_pooled"] = rank(pooled.reshape(-1, 192))
    return dict(groups=n, valid_labels=int(visible.sum()), metrics=all_metrics, ranks=ranks)


def main() -> None:
    args, gpu = run.data.video.options(), run.data.lewm.visual.setup()
    book = run.Clips(args.pilot)
    root, cache = run.paths(args.pilot)
    record = signed(root/"submitted.json")
    check(run.design(args.pilot, gpu, book) == read(root/"design.json")
          and record["design"] == sha(root/"design.json"), "Changed source")
    heads = run.archive.retrieve(cache/"heads.npz", record["arrays"]["heads"])
    gap = rebuild(book.clips("fit", (*LAYERS, "binary", "measured", "z")), heads)
    reports = {}
    for part in ("calibration", "diagnostic"):
        arr = book.clips(part, (*LAYERS, "z", "prediction", "measured"))
        outputs = run.archive.retrieve(cache/(part+".npz"), record["arrays"][part])
        peak = verify(arr, heads, outputs)
        reports[part] = dict(**metrics(arr, outputs, book.families(part)), gap=peak)
        print("Rebuilt scene content", part, flush=True)
    passed = all(v["metrics"]["late"]["joint"] >= .90 for v in reports.values())
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), fit_error=gap,
                                     groups=reports, passed=passed), args.verify)


if __name__ == "__main__":
    main()
