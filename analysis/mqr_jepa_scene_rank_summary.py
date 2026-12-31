"""Verify signed common-pool PushT comparisons and apply the two cross-panel Holm families."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_blend as run

OUT = run.pools.base.OUT/"scene_blend"/"joint.json"
PANELS = ("dev", "public")
PAIRS = ("mixed_pose-pose_only", "ring-mixed_pose", "penalty_pose-pose_only")


def joint(tests: dict, contrasts: tuple[str, ...]) -> dict:
    """Keep an empty AUC in the multiplicity count while never fabricating a score."""
    required = {f"{part}/{metric}-{pair}" for part in PANELS for metric in ("auc", "won")
                for pair in contrasts}
    if set(tests) != required or not all(t is None or 0. <= t["p"] <= 1. for t in tests.values()):
        raise ValueError("Different cross-panel family")
    adjusted = holm({k: 1. if q is None else q["p"] for k, q in tests.items()})
    return {k: None if q is None else dict(q, joint_holm=adjusted[k]) for k, q in tests.items()}


def auc(scores: np.ndarray, success: np.ndarray) -> np.ndarray:
    """Fraction of lower-cost wins using the sorted failure costs and half credit for ties."""
    if (scores.ndim != 2 or scores.shape[1:] != success.shape or not np.isfinite(scores).all()
            or success.dtype != bool or len(success) == 0):
        raise ValueError("Invalid candidate outcomes")
    if success.all() or not success.any():
        return np.full(len(scores), np.nan)
    out = []
    for row in scores:
        loss, win = np.sort(row[~success]), row[success]
        lesser = loss.searchsorted(win, side="left")
        leq = loss.searchsorted(win, side="right")
        out.append(float(np.mean(2*len(loss)-lesser-leq)/(2*len(loss))))
    return np.array(out)


def verify_panel(part: str) -> tuple[dict, dict, dict]:
    """Recover paired contrasts from individual simulated episodes, without GPU calls."""
    args = argparse.Namespace(part=part, pilot=0)
    rank, original = run.pools.paths(args)
    blend, revised = run.paths(args)
    parents = {}
    for p in (rank, blend):
        a, b = signed(p/"audit.json"), signed(p/"submitted.json")
        cfg = read(p/"design.json")
        check(b["design"] == sha(p/"design.json") and a["submitted"] == sha(p/"submitted.json")
              and cfg["part"] == part and a["n"] == len(cfg["selection"]) == len(a["checks"]) == 50
              and not cfg["pilot"], "Unknown panel")
        parents[p] = a, b, cfg
    r, base, cfg = parents[rank]
    m, newer, settings = parents[blend]
    check(settings["source"] == sha(rank/"audit.json") and settings["groups"] == cfg["groups"]
          and settings["selection"] == cfg["selection"] and settings["parent"] == r["submitted"]
          and settings["methods"] == list(run.METHODS), "Independent candidate sets")
    names = cfg["methods"]
    i = names.index("ring")
    table, prior, post, counts = [], [], [], []
    for j in range(50):
        k = f"{j:03d}"
        p = rank/"checks"/(k+".json")
        record = signed(p)
        check(record["parent"] == r["submitted"] and sha(p) == r["checks"][k] and record["slot"] == j,
              "Reordered source")
        x = run.archive.retrieve(original/(k+"-branches.npz"), record["arrays"])
        a = run.archive.retrieve(original/(k+"-scored.npz"), base["scores"][k])
        y = run.archive.retrieve(revised/(k+"-replay.npz"), m["checks"][k])
        b = run.archive.retrieve(revised/(k+"-means.npz"), newer["decisions"][k])
        hits = x["first"][:300] > 0
        counts.append(int(hits.sum()))
        table.append((auc(a["scores"], hits), auc(b["scores"], hits)))
        prior.append(x["first"][300:])
        post.append(y["first"])
        for t in set(names).intersection(run.METHODS):
            x1, y1 = names.index(t), run.METHODS.index(t)
            check(prior[-1][x1] == post[-1][y1] and all(np.array_equal(a[w][x1], b[w][y1])
                  for w in ("scores", "queues", "elite")), "Common policy inconsistent")
    check(counts == r["counts"] and sum(0 < v < 300 for v in counts) == r["informative"] == m["informative"],
          "Different number of informative sources")
    mask = np.array([0 < v < 300 for v in counts])
    groups = np.asarray(cfg["groups"])
    for j, (keys, stats, hits) in enumerate(((names, r, prior), (list(run.METHODS), m, post))):
        first = np.stack(hits)
        scores = np.stack([v[j] for v in table])
        for q, n in enumerate(keys):
            item = stats["methods"][n]
            check(first[:, q].tolist() == item["first"] and item["success"] == (first[:, q] > 0).sum()
                  and (abs(scores[mask, q].mean()-item["auc"]) < 2.e-14 if mask.any() else item["auc"] is None),
                  "AUC or execution mismatch")
        for key, t in stats["comparisons"].items():
            metric, pair = key.split("-", 1)
            a, b = (i, keys.index(pair)) if not j else tuple(keys.index(s) for s in pair.split("-"))
            d = (scores[mask, a]-scores[mask, b] if metric == "auc" else
                 (first[:, a] > 0).astype(int)-(first[:, b] > 0))
            if not len(d):
                check(t is None, "Spurious AUC")
                continue
            check(len(d) == t["n"] and abs(float(d.mean())-t["delta"]) < 2.e-14
                  and t["clusters"] == np.unique(groups[mask] if metric == "auc" else groups).size,
                  "Mismatched paired endpoint")
            if metric == "won":
                entry = t if j else stats["methods"][pair]
                check(entry["saved"] == (d > 0).sum() and entry["lost"] == (d < 0).sum(), "Unpaired hits")
    summary = dict(rank=sha(rank/"audit.json"), blend=sha(blend/"audit.json"),
                   n=50, groups=len(set(groups)), informative=int(mask.sum()), branches=50*300,
                   saved=r["methods"]["original"]["saved"], lost=r["methods"]["original"]["lost"])
    return summary, {part+"/"+k: v for k, v in r["comparisons"].items() if k.endswith("-original")}, {
        part+"/"+k: v for k, v in m["comparisons"].items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    reports, primary, novel = {}, {}, {}
    for part in PANELS:
        reports[part], a, b = verify_panel(part)
        primary.update(a)
        novel.update(b)
    run.seal(OUT, dict(code=sha(Path(__file__)), panels=reports, primary=joint(primary, ("original",)),
                       exploratory=joint(novel, PAIRS)), args.verify)
    print("Checked cross-panel ranking and elite execution")


if __name__ == "__main__":
    main()
