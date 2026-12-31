"""Verify all shapes and forecasts before comparing the physical probe metrics."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_protected_forecasts as previous
from analysis import mqr_jepa_shape_lift as chart
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_shape_forecasts as run

training, fit, rgb, sha = run.training, run.fit, run.rgb, run.sha
storage, study = fit.storage, run.previous
_originals = previous.originals


def rebuild(gpu: str, receipt: dict, view: str) -> tuple:
    """Use the original bytes and full independent color-moment formulas."""
    raw, old, actions, baseline, stats = _originals(gpu, receipt)
    admitted, encoded, params = training.release(gpu)
    check(view in (admitted, "rotated"), "Unapproved front end")
    _, cache = training.chart.paths(0)
    codes = {}
    for part in rgb.PARTS:
        code, grid, _ = chart.pixels(raw, part, 0, encoded["hashes"][part], stats)
        check(code.shape == baseline[part].shape and np.max(np.abs(code-baseline[part])) < 2.e-6,
              "Different RGB inputs")
        data = storage.retrieve(cache/(part+".npz"), encoded["files"][part])
        chart.maps(code, grid, params, False, data)
        codes[part] = data[view].astype(np.float32)
    return raw, old, actions, codes, stats


def scores(rows: dict) -> dict:
    """Keep the 25th-step endpoint, separately normalized physical axes, and paired hold."""
    result = {}
    for field in ("object", "yaw", "pusher", "speed", "geometry"):
        observed, keep, hold = (rows[name+"_"+field] for name in ("z","keep","hold"))
        check(observed.shape == (372,8) and keep.shape == hold.shape == (372,7)
              and all(np.isfinite(x).all() for x in (observed,keep,hold)), "Missing probe rows")
        result[field] = keep[:,4]
        result["observed_"+field] = observed.mean(1)
        result["hold_"+field] = hold[:,4]
        result["gain_"+field] = hold[:,4]-keep[:,4]
    for prefix in ("", "hold_", "observed_", "gain_"):
        check(np.allclose(result[prefix+"geometry"],
                          .5*(result[prefix+"object"]+result[prefix+"yaw"]), atol=1.e-12, rtol=0.),
              "Changed weighting of position and yaw")
    return result


def summarize(groups: dict) -> dict:
    """Contrast only like physical units. Inverse-image MSE remains within each view."""
    baseline = "chosen/bounded_ring"
    keys = set(groups)
    required = {g+"/"+m for g in ("code","rotated","chosen") for m in ("bounded","bounded_ring")}
    check(required <= keys and all(set(v)==set(TRAIN) for v in groups.values()), "Unpaired views")
    means, differences = {}, {}
    for field in groups[baseline][TRAIN[0]]:
        rows = {g:np.stack([records[w][field] for w in TRAIN]) for g,records in groups.items()}
        check(all(x.shape == (3,372) and np.isfinite(x).all() for x in rows.values()), "Bad contrast grid")
        means[field] = {name:float(values.mean()) for name,values in rows.items()}
        if field in ("geometry","yaw","observed_geometry","observed_yaw","gain_geometry","gain_yaw"):
            pairs = {baseline+"-"+g:rows[baseline]-x for g,x in rows.items() if g != baseline}
            for group in ("rotated", "code"):
                effect = rows[group+"/bounded_ring"]-rows[group+"/bounded"]
                pairs[group+"_ring"] = effect
                pairs["ring_interaction_"+group] = rows[baseline]-rows["chosen/bounded"]-effect
            differences[field] = {name:previous.scoring.metric.contrast(x) for name,x in pairs.items()}
    return dict(means=means, contrasts=differences)


def aggregate(verify: bool) -> None:
    grid, sources = {}, {}
    original = rgb.verified(study.OUT/"scores.json")
    for name in ("code", *training.VIEWS):
        folder, cache = ((study.OUT, study.CACHE) if name == "code" else
                         (training.OUT/name/"forecasts", training.CACHE/name/"forecasts"))
        result = rgb.verified(folder/"scores.json") if verify or name == "code" else read(folder/"scores.json")
        receipt = rgb.verified(folder/"receipts.json")
        check(result["receipt"] == sha(folder/"receipts.json") and result["labels"] == original["labels"] and
              receipt["origins"] == rgb.verified(study.OUT/"receipts.json")["origins"],
              "Different state labels or origins")
        sources[name] = sha(folder/"scores.json")
        for key in training.NAMES.get(name, training.NAMES["chosen"]):
            rows = grid[name+"/"+key] = {}
            for w in TRAIN:
                item = result["models"][str(w)][key]
                data = storage.retrieve(cache/f"s{w}-{key}-scores.npz", item["rows"])
                rows[w] = scores(data)
    rgb.seal(training.OUT/"forecasts.json", dict(sources=sources, **summarize(grid)), verify)


def audit(args) -> None:
    if args.pilot:
        previous.pilot()
        return
    gpu = fit.old.bind()
    marker = run.parents(gpu)
    # Validate both panels before opening state targets for this experiment.
    prepared = {}
    for group in training.VIEWS:
        with run.scope(group, gpu) as view:
            book = study.trained(gpu)
            receipt = rgb.verified(study.OUT/"receipts.json")
            with patch.object(previous, "originals", lambda key, rec: rebuild(key, rec, view)):
                prepared[group] = (book, receipt, previous.checked(gpu, book, receipt))
    for group in training.VIEWS:
        with run.scope(group, gpu):
            def checked(key, book, receipt):
                saved, submission, audit_rows = prepared[group]
                check(key == gpu and book == saved and receipt == submission, "Changed forecast inputs")
                return audit_rows

            with patch.object(previous, "checked", checked):
                previous.audit(args)
    check(marker == run.parents(gpu), "Changed training inputs")
    aggregate(args.verify)
    print("Verified paired shape forecasts", flush=True)


if __name__ == "__main__":
    audit(fit.baseline.options())
