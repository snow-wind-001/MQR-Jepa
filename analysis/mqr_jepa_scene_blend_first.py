"""Decompose LeWM and repaired-code risk on already signed first-window recordings."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_scene_motion as reference
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_bridge as parent

FILE = parent.data.base.OUT/"scene_blend"/"first.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_scene_blend_protocol.md"


def components(z: np.ndarray, v: np.ndarray, goal: np.ndarray, verify: bool) -> dict:
    """Separate average squared error, squared error of the average and disagreement."""
    if (z.ndim != 2 or z.shape != goal.shape or z.shape[-1] != 192 or v.ndim != 3
            or v.shape[1:] != z.shape or not all(np.isfinite(x).all() for x in (z, v, goal))):
        raise ValueError("Need [examples,192] base, target and [seeds,examples,192] repaired codes")
    a, b, g = z.astype(float)[None], v.astype(float), goal.astype(float)[None]
    baseline = np.square(a-g).mean(-1)
    repaired = np.square(b-g).mean(-1)
    average = .8*baseline+.2*repaired
    if verify:
        step = b-a
        # Derive the same terms using inner products of error and displacement.
        size = (step*step).mean(-1)
        mixture = baseline+.4*((a-g)*step).mean(-1)+.04*size
        charge = .16*size
    else:
        mixture = np.square(.8*a+.2*b-g).mean(-1)
        charge = average-mixture
    check(np.allclose(average, mixture+charge, atol=2.e-14, rtol=1.e-12)
          and np.all(charge >= -1.e-14), "Invalid mixture decomposition")
    return dict(frozen=baseline, repaired=repaired, mixed=mixture, disagreement=charge, cost=average)


def by_scene(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    if x.ndim != 2 or groups.shape != (x.shape[1],):
        raise ValueError("Expected aligned initial scene IDs")
    return np.stack([x[:, groups == g].mean(1) for g in np.unique(groups)], axis=1)


def numbers(a: dict) -> dict:
    """Make double-precision rounding explicit when checking equivalent expressions."""
    return {k: round(float(v), 12) for k, v in a.items()}


def run(verify: bool) -> None:
    root, cache = parent.paths(0)
    cfg = read(root/"design.json")
    current, book, _, _ = parent.sources(0, cfg["gpu"])
    audit, sub = signed(root/"audit.json"), signed(root/"submitted.json")
    check(current == cfg and audit["submitted"] == sha(root/"submitted.json")
          and sub["design"] == sha(root/"design.json"), "Unverified first-window data")
    reports, tests = {}, {}
    for part in reference.LEVELS:
        x = book.clips(part, ("z", "prediction"))
        z, target, group = x["prediction"][:, 0, -1], x["z"][:, 5], book.families(part)
        check(np.unique(group).tolist() == audit["reports"][part]["groups"], "Different initial scene")
        draws = np.random.default_rng(492103).integers(12, size=(10000, 12))
        raw = parent.archive.retrieve(cache/(part+"_scores.npz"), audit["pairs"][part])
        rows = []
        for seed in cfg["seeds"]:
            key = f"{part}-{seed}"
            row = parent.archive.retrieve(cache/(key+".npz"), sub["outputs"][key])
            check(np.array_equal(row["pose_codes"][:, -1], z), "Pose-only head changed frozen codes")
            rows.append(row)
        arms = {}
        for k in (*cfg["variants"], *cfg["masks"]):
            codes = np.stack([r[k+"_codes"][:, -1] for r in rows])
            errors = components(z, codes, target, verify)
            data = {name: by_scene(e, group) for name, e in errors.items()}
            for name, label in (("frozen", "frozen"), ("repaired", k)):
                check(np.max(abs(data[name]-raw["first_"+label+"_code"][:, :, -1])) <= 1.e-12,
                      "Different family score")
            result = dict(means=numbers({m: e.mean() for m, e in data.items()}),
                          mixed_per_seed=np.round(data["mixed"].mean(1), 11).tolist())
            if k != "pose":
                # Round at 11 decimals only after validating every unrounded scene against the parent.
                t = reference.paired(np.round(data["mixed"]-data["frozen"], 11), draws)
                result["test"] = t
                tests[part+"/"+k] = t["p"]
            arms[k] = result
        reports[part] = dict(rows=len(group), groups=len(np.unique(group)), arms=arms)
    for tag, p in reference.holm(tests).items():
        part, k = tag.split("/")
        reports[part]["arms"][k]["test"]["holm"] = p
    parent.seal(FILE, dict(protocol=sha(PROTOCOL), code=sha(Path(__file__)), parent=sha(root/"audit.json"),
                           reports=reports, comparisons=len(tests)), verify)
    print("Checked first-window mixtures", len(tests), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
