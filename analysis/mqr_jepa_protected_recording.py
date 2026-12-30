"""Reconstruct each simulated projector, check spectral bounds, and score real-video transfer."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_protected_training as train
from analysis import mqr_jepa_recorded_content as camera
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_protected_recording as run

proof, theory, sha = camera.proof, camera.proof.theory, run.sha


def check_geometry(c: np.ndarray, z: np.ndarray, ids: np.ndarray, rho: float) -> dict:
    """Certify actual nonconstant global and within-episode observations at a single snapshot."""
    check(c.shape == z.shape and c.ndim == 2 and ids.shape == (len(c),)
          and np.isfinite(z).all() and np.isfinite(c).all() and np.isfinite(rho) and rho >= 0.,
          "Misaligned spectra")
    result = {}
    for key in ("global", "within"):
        x, y = c.astype(float), z.astype(float)
        groups = ids if key == "within" else np.zeros_like(ids)
        for g in np.unique(groups):
            mask = groups == g
            x[mask] -= x[mask].mean(0)
            y[mask] -= y[mask].mean(0)
        output = theory.spectrum(y)
        displacement = float(np.linalg.norm(y-x)/np.linalg.norm(x))
        stats = dict(displacement=displacement, rank=theory.entropy_rank(output), top=float(output[0]))
        if rho < 1.:
            upper, floor = theory.envelope(theory.spectrum(x), rho)
            excess = float(np.max(np.cumsum(output)-upper))
            check(displacement <= rho+1.e-9 and stats["rank"] >= floor-1.e-9 and excess <= 1.e-9,
                  "Invalid per-snapshot spectral certificate")
            stats.update(excess=excess, min_rank=floor, max_top=float(upper[0]))
        result[key] = stats
    return result


def changed(a: np.ndarray, b: np.ndarray) -> dict:
    check(a.shape == b.shape and a.ndim == 3 and a.shape[-1] == 5, "Wrong retrieval panel")
    removed = (~np.any(a[..., None] == b[:, :, None, :], -1)).sum(-1)
    return dict(sets=(removed > 0).sum(0).tolist(), entries=removed.sum(0).tolist())


def compare(rows: dict, fixed: dict, original: np.ndarray) -> dict:
    check(len(original) == 14 and len(np.unique(original)) == 14
          and ((0 <= original) & (original < 56)).all(), "Repeated or in-sample source test")
    result = {}
    for name, a in rows.items():
        v, b = np.asarray(a), np.asarray(fixed[name])
        check(v.shape == b.shape == (56, 3) and np.array_equal(v[:, 1], b[:, 1]), "Different labels")
        result[name] = {}
        for group, idx in (("all", np.arange(56)), ("original_test", original)):
            d = v[idx, 0]-b[idx, 0]
            denominator = v[idx, 1].mean()
            check(denominator > 0., "Empty target variation")
            result[name][group] = dict(relative=float(v[idx, 0].mean()/denominator),
                                         delta=float(d.mean()/denominator), improved=int((d < 0).sum()),
                                         worse=int((d > 0).sum()), equal=int((d == 0).sum()))
    return result


def source_test() -> np.ndarray:
    manifest = read(run.origins.OUTPUT)
    check(manifest["code"] == sha(Path(run.origins.__file__)) and len(manifest["episodes"]) == 136
          and manifest["local"] == run.clips.assets.FILES[run.clips.assets.DATA][1], "Changed original data")
    return np.asarray(sorted(r["local"]-80 for r in manifest["episodes"] if r["split"] == "test"))


def evaluate(view: str, source: dict, data: dict, saved: dict, reference: dict, original: np.ndarray,
             name: str, parameters: dict) -> dict:
    c, z, idx = data["reference"], saved["z"], saved["idx"]
    expected, info = train.projection(c.astype(float), name, parameters)
    check(z.shape == expected.shape and z.dtype == np.float32 and np.isfinite(z).all()
          and np.allclose(z, expected, rtol=1.e-6, atol=5.e-6), "Different simulated projector")
    x, y = (camera.unique_representation(q[558:], data["frames"][558:], data["starts"][558:])
            for q in (c, expected))
    check(np.array_equal(x[1], y[1]) and np.array_equal(data["starts"], source["starts"]),
          "Episode boundaries changed")
    features = check_geometry(x[0], y[0], x[1], info["radius"])
    score, raw = camera.metrics(z, idx, source)
    if run.fit.RECIPES[name].image == "fixed":
        check(np.array_equal(z, c) and np.array_equal(idx, data["closest"][1])
              and raw == reference["per_episode"]["reference"], "Identity panel differs from C")
    return dict(view=view, bound=info, geometry=features, max_roundoff=float(np.max(abs(z-expected))),
                against_c=changed(idx, data["closest"][1]), rounding=changed(idx, camera.matches(expected)),
                relative=compare(raw, reference["per_episode"]["reference"], original),
                scores=score, per_episode=raw)


def audit(verify: bool) -> None:
    record, trained, test = run.recording(), run.training(), source_test()
    source = run.OUT/"submitted.json"
    book = run.fit.rgb.verified(source)
    reference = read(run.clips.OUT/"scores.json")["views"]
    config = run.design()
    check(config == read(run.OUT/"design.json") and book["design"] == sha(run.OUT/"design.json"),
          "Changed projection experiment")
    result = {}
    for view in run.clips.VIEWS:
        data, inputs = run.inputs(record, view), run.clips.corpus(view)
        for w in TRAIN:
            for name in run.fit.RECIPES:
                key = f"{view}-s{w}-{name}"
                saved = run.storage.retrieve(run.CACHE/(key+".npz"), book["panels"][key])
                state = run.parameters(trained, w, name)
                result[key] = evaluate(view, inputs, data, saved, reference[view], test, name, state)
            print("Checked real camera transfer", view, w, flush=True)
    check(result.keys() == book["panels"].keys() and config == run.design(), "Missing frozen projector")
    run.sim.write(run.OUT/"scores.json", dict(source=sha(source), panels=result), verify)
    print("Verified frozen real-video projections", len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    audit(p.parse_args().verify)
