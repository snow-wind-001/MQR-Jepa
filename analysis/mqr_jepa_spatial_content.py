"""Inspect pooled and unpooled content under a fixed physical coordinate system."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rgb_content as prior
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_spatial_training import pooled
from experiments import mqr_jepa_spatial_content as run

fit, rgb, storage, sha = run.fit, run.rgb, run.storage, run.sha
CHANNELS, PRIMARY = run.CHANNELS, fit.PRIMARY


def validate(data: dict, name: str, n: tuple[int, int] = (384, 372)) -> float:
    """Independent pre-label checks including the hidden tokens, layouts and DCT."""
    rule = fit.RECIPES[name]
    arms = rgb.ARMS + (rgb.MEMORY if name == PRIMARY else ())
    expected = {"tokens", *arms, *(p+"_"+k for p in run.PARTS for k in CHANNELS)}
    check(set(data) == expected and all(x.dtype == np.float32 and np.isfinite(x).all() for x in data.values()),
          "Incomplete representation panel")
    rgb.behavior({k: data[k] for k in arms}, n[-1], name == PRIMARY)
    for part, count in zip(run.PARTS, n, strict=True):
        check(all(data[part+"_"+k].shape == (count, 8, 192) for k in CHANNELS), "Unexpected sample layout")
        if not rule.spatial:
            check(np.array_equal(data[part+"_mirror"], data[part+"_z"]), "Changed class-only output")
    x = data["tokens"]
    check(x.shape == (run.MICRO, 257, 192), "Missing final tokens")
    codes = {k: data["evaluation_"+k].reshape(-1, 192)[:len(x)] for k in ("h", "cls", "mean")}
    check(np.array_equal(codes["cls"], x[:, 0]), "Wrong raw CLS")
    gap = max(np.max(abs(codes["h"] - pooled(x, rule.spatial))),
              np.max(abs(codes["mean"] - x[:, 1:].astype(float).mean(1))))
    check(gap < 1.e-4, "Incorrect spatial summary")
    return float(gap)


def standardized(data: dict) -> dict:
    """Use only the probe Z distribution, identical coordinates for true and imagined features."""
    x = data["probe_z"].astype(float).reshape(-1, 192)
    mu, sigma = x.mean(0), x.std(0).clip(1.e-10)

    def rms(a):
        return float(np.sqrt(np.mean(((a-mu)/sigma)**2)))

    return dict(actual=rms(data["evaluation_z"]), p25=rms(data["keep"][:, 4]),
                scale_min=float(sigma.min()), scale_median=float(np.median(sigma)))


def measure(data: dict, cal: np.ndarray, truth: np.ndarray, name: str) -> tuple:
    """Class and mean get their own readers, mirrored coordinates use the original Z reader."""
    subset = {k: v for k, v in data.items() if k in (*rgb.ARMS, *rgb.MEMORY) or
              k in {p+"_"+f for p in run.PARTS for f in ("h", "z")}}
    item, rows, ends = prior.evaluate(subset, cal, truth, name == PRIMARY)
    for label in ("cls", "mean"):
        _, record, desc = prior.observed(*(data[p+"_"+label] for p in run.PARTS), cal, truth)
        item["images"][label] = desc
        rows.update({label+"_"+k: v for k, v in record.items()})
    reader = prior.metric.StateProbe.fit(data["probe_z"], cal)
    check(digest(reader.coefficients) == item["images"]["z"]["probe"], "Different deployment probe")
    mirror = reader.error(data["evaluation_mirror"], truth)
    mirror["geometry"] = prior.combined(mirror)
    item["mirror"] = prior.compact(mirror)
    item["standardized"] = standardized(data)
    rows.update({"mirror_"+k: v for k, v in mirror.items()})
    ends["mirror"] = mirror["geometry"].mean(1)
    return item, rows, ends


def matched(original: dict, w: int, idx: int, name: str, cal: np.ndarray,
            truth: np.ndarray, book: dict) -> dict:
    """Re-score the signed old arrays in exactly the same probe and physical units."""
    sample = storage.retrieve(rgb.path(w, name, idx), original["models"][str(w)][str(idx)][name])
    _, rows, ends = prior.evaluate(sample, cal, truth, name == prior.PRIMARY)
    recorded = book["panels"][str(idx)]["models"][str(w)][name]["rows"]
    check({k: digest(v) for k, v in rows.items()} == recorded, "Changed RGB comparator")
    return ends


def compare(tab: dict, initial: dict) -> dict:
    def values(source, name, k):
        a = np.stack([source[w][name][k] for w in TRAIN])
        check(a.shape == (3, 372) and np.isfinite(a).all(), "Incomplete endpoint grid")
        return a

    result = {}
    effects = (("spatial_free_ring", "spatial_free"), ("spatial", "spatial_free"),
               ("spatial", "cls"), ("cls_ring", "cls"))
    for field in ("image", "forecast"):
        section = result[field] = {}
        for name in (*fit.RECIPES, *run.BASES):
            now = values(tab, name, field)
            section[name+"_minus_initial"] = prior.metric.contrast(now - values(initial, name, field))
            if name != PRIMARY:
                section[PRIMARY+"_minus_"+name] = prior.metric.contrast(values(tab, PRIMARY, field)-now)
        for a, b in effects:
            section[a+"_minus_"+b] = prior.metric.contrast(values(tab, a, field)-values(tab, b, field))
        for k in (("mirror",) if field == "image" else ("hold", "mismatch", "neutral", *rgb.MEMORY)):
            section[PRIMARY+"_minus_"+k] = prior.metric.contrast(
                values(tab, PRIMARY, field)-values(tab, PRIMARY, k))
    return result


def validate_grid(gpu: str, receipt: dict) -> tuple:
    plan, raw = rgb.registered(gpu)
    check(receipt["design"] == sha(run.OUT/"design.json") and run.design(gpu) == read(run.OUT/"design.json")
          and receipt["origins"] == plan["windows"][4096:] and len(receipt["origins"]) == 756,
          "Changed spatial protocol")
    inputs = rgb.probe_inputs(raw, False)
    check(receipt["inputs"] == {p: {k: digest(x) for k, x in part.items()} for p, part in inputs.items()},
          "Replaced evaluation data")
    del inputs
    check(set(receipt["models"]) == set(map(str, TRAIN)), "Missing fitted seeds")
    worst = 0.
    for w in TRAIN:
        panel = receipt["models"][str(w)]
        check(set(panel) == set(map(str, fit.SNAPSHOTS)), "Missing snapshots")
        groups = {}
        for idx in fit.SNAPSHOTS:
            group = panel[str(idx)]
            check(set(group) == set(fit.RECIPES), "Missing model")
            for name, spec in fit.RECIPES.items():
                data = storage.retrieve(run.path(w, name, idx), group[name])
                worst = max(worst, validate(data, name))
                if idx == 0:
                    run.initial(data, spec.spatial, groups)
    original = rgb.verified(rgb.OUT / "receipts.json")
    check(original["origins"] == receipt["origins"] and original["inputs"] == receipt["inputs"]
          and original["design"] == sha(rgb.OUT/"design.json") == run.FROZEN, "Changed original RGB data")
    return raw, original, worst


def pilot() -> None:
    """Exercise the full measurement code without querying a robot, corpus or label."""
    rng = np.random.default_rng(7963)
    images = {k: rng.standard_normal((v, 8, 192)).astype(np.float32)
              for k, v in zip(run.PARTS, (5, 6), strict=True)}
    data = {part+"_"+key: x for part, x in images.items() for key in CHANNELS}
    for k in (*rgb.ARMS, *rgb.MEMORY):
        data[k] = images["evaluation"][:, 1:].copy()
    truth = [v[:, :, :8].astype(float) for v in images.values()]
    item, rows, ends = measure(data, *truth, PRIMARY)
    check(np.array_equal(rows["mirror_geometry"], rows["z_geometry"]) and
          np.allclose(rows["keep_geometry"], rows["z_geometry"][:, 1:], atol=1.e-14, rtol=1.e-14) and
          np.array_equal(ends["forecast"], rows["keep_geometry"][:, 4]) and
          np.isfinite(list(item["standardized"].values())).all(), "Synthetic probe mismatch")
    print("Verified spatial scoring on synthetic labels", flush=True)


def audit(args) -> None:
    if args.pilot:
        pilot()
        return
    check(not args.resume, "No partial scoring of RGB submissions")
    gpu = fit.old.bind()
    book = run.trained(gpu)
    path = run.OUT/"receipts.json"
    receipt = rgb.verified(path)
    raw, original, worst = validate_grid(gpu, receipt)
    # Only at this point may the scorer access physical labels, including prior scores.
    cal, truth = (prior.target(k, raw) for k in run.PARTS)
    labels = dict(probe=digest(cal), evaluation=digest(truth))
    old = rgb.verified(rgb.OUT/"scores.json")
    check(labels == old["labels"] and old["receipt"] == sha(rgb.OUT/"receipts.json"),
          "Different physical probe or evaluation")
    contents = {}
    baseline = None
    for idx in fit.SNAPSHOTS:
        grid, ends = {}, {}
        for w in TRAIN:
            entries, metrics = {}, {}
            for name in run.BASES:
                metrics[name] = matched(original, w, idx, name, cal, truth, old)
            for name in fit.RECIPES:
                path_i = run.path(w, name, idx)
                values = storage.retrieve(path_i, receipt["models"][str(w)][str(idx)][name])
                item, rows, metrics[name] = measure(values, cal, truth, name)
                record = path_i.with_name(path_i.stem+"-scores.npz")
                item["rows"] = storage.retain(record, rows, args.verify)
                entries[name] = item
            grid[str(w)], ends[w] = entries, metrics
            print("Checked spatial content", idx, w, flush=True)
        if not idx:
            baseline = ends
        contents[str(idx)] = dict(models=grid, comparisons=compare(ends, baseline))
    check(book == run.trained(gpu) and receipt == rgb.verified(path) and
          run.design(gpu) == read(run.OUT/"design.json") and old == rgb.verified(rgb.OUT/"scores.json"),
          "Changed evidence during scoring")
    rgb.seal(run.OUT/"scores.json", dict(receipt=sha(path), labels=labels, panels=contents,
             prior=sha(rgb.OUT/"scores.json"), max_pooling_error=worst), args.verify)
    print("Verified spatial content probes", len(contents), flush=True)


if __name__ == "__main__":
    audit(fit.options())
