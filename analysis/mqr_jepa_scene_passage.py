"""Separate first passage from endpoint recognition on already executed PushT branches."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import BASE, sha, signed

OUT = BASE/"lewm_push/scene_passage.json"
METHODS = ("original", "ring", "five", "actual_code", "actual_state")
CATEGORIES = ("first", "end", "end_never", "left_never")


def terminal(states: np.ndarray, target: np.ndarray, first: np.ndarray, verify: bool) -> np.ndarray:
    """Return normalized final error. Check [N,7] states against one goal and first hits."""
    if (states.shape != (len(first), 7) or target.shape != (7,) or first.shape != (len(states),)
            or not np.isfinite(states).all() or not np.isfinite(target).all()
            or not np.isin(first, np.arange(26)).all()):
        raise ValueError("Invalid physical records")
    delta = states-target
    angle = abs(delta[:, 4])
    error = np.maximum(np.linalg.norm(delta[:, :4], axis=1)/20., np.minimum(angle, 2*np.pi-angle)/(np.pi/9))
    hit = error < 1.
    if verify:
        expected = np.array([np.linalg.norm(target[:4]-s[:4]) < 20.
                             and min(abs(s[4]-target[4]), 2*np.pi-abs(s[4]-target[4])) < np.pi/9
                             for s in states])
        check(np.array_equal(expected, hit), "Different terminal classification")
    check(np.all(~hit | (first > 0)) and np.all((first != 25) | hit), "Incoherent first-passage labels")
    return error


def pairs(cost: np.ndarray, pos: np.ndarray, neg: np.ndarray, verify: bool) -> np.ndarray:
    """Conditional AUC with one half credit for ties and explicit control of the negative set."""
    check(pos.shape == neg.shape == cost.shape[1:] and cost.ndim == 2 and pos.dtype == neg.dtype == bool
          and not (pos & neg).any() and np.isfinite(cost).all(), "Invalid comparison")
    if not pos.any() or not neg.any():
        return np.full(len(cost), np.nan)
    if verify:
        v = cost[:, neg, None]-cost[:, None, pos]
        n = 2*(v > 0).sum((1, 2))+(v == 0).sum((1, 2))
    else:
        n = []
        for row in cost:
            losing = np.sort(row[neg])
            a = losing.searchsorted(row[pos], side="left")
            b = losing.searchsorted(row[pos], side="right")
            n.append((2*len(losing)-a-b).sum())
        n = np.array(n)
    return n/(2*pos.sum()*neg.sum())


def split(cost: np.ndarray, won: np.ndarray, end: np.ndarray, verify: bool) -> np.ndarray:
    """Split first-hit positives into disjoint strata using the same never-hit negatives."""
    check(not np.any(end & ~won), "Impossible exit")
    left = won & ~end
    a = np.stack([pairs(cost, p, n, verify) for p, n in
                  ((won, ~won), (end, ~end), (end, ~won), (left, ~won))])
    if won.any() and (~won).any():
        reconstructed = np.nan_to_num(a[2])*end.sum()+np.nan_to_num(a[3])*left.sum()
        check(np.max(abs(reconstructed/won.sum()-a[0])) < 1.e-14, "Mismatched candidate strata")
    return a


def row(pool: dict, rank: dict, record: dict, target: np.ndarray, verify: bool) -> dict:
    """Score four image comparisons and a physical consistency check, with no new execution."""
    path, goal, raw = pool["path"].astype(float), pool["goal"].astype(float), pool["raw"]
    check(path.shape == (300, 6, 192) and goal.shape == (1, 192), "Invalid LeWM horizon")
    d = np.square(path[:, 1:]-goal).sum(-1)
    check(np.allclose(d[:, -1], raw, rtol=1.e-6, atol=1.e-6)
          and np.array_equal(rank["scores"][0], raw), "Predicted endpoint mismatch")
    first = record["first"]
    error = terminal(record["endpoints"], target, first, verify)
    won, end = first[:300] > 0, error[:300] < 1.
    visible = np.stack([raw, rank["scores"][1], d.min(1)])
    truth = np.square(record["codes"].astype(float)-goal).sum(-1)
    scores = np.vstack((visible, truth, error[:300]))
    auc = split(scores, won, end, verify)
    check(np.isnan(auc[1, -1]) or auc[1, -1] == 1., "Physical score mismatch")
    elite = np.vstack((rank["elite"][:2], np.argsort(visible[2], kind="stable")[:30]))
    masks = np.zeros_like(visible, dtype=bool)
    np.put_along_axis(masks, elite, True, axis=1)
    check((masks.sum(1) == 30).all(), "Incorrect elite counts")
    for v, a in zip(visible, masks, strict=True):
        check(v[a].max() <= v[~a].min(), "Invalid elite ordering")
    entering, leaving = masks[1] & ~masks[0], masks[0] & ~masks[1]
    item = dict(auc=auc, positives=int(won.sum()), terminal=int(end.sum()),
                top=won[elite[:, 0]], selected=won[elite].sum(-1),
                mean_won=first[300:302] > 0, mean_end=error[300:302] < 1.,
                turnover=np.array([entering.sum(), won[entering].sum(), won[leaving].sum()]))
    check(item["selected"][1]-item["selected"][0] == item["turnover"][1]-item["turnover"][2],
          "Invalid elite replacement")
    return item


def summarize(rows: list[dict], groups: list[int]) -> dict:
    """Aggregate equally by origin, resampling only the scene clusters of informative origins."""
    a = np.stack([r["auc"] for r in rows])
    check(a.shape == (len(groups), 4, len(METHODS)), "Incomplete panel")
    available = np.isfinite(a[:, :, 0])
    check(np.all(np.isfinite(a) == available[:, :, None]), "Inconsistent pairs")

    def table(mask, metrics):
        return dict(n=int(mask.sum()), clusters=len(set(np.asarray(groups)[mask])),
                    **{CATEGORIES[j]: dict(zip(METHODS, a[mask, j].mean(0).tolist(), strict=True))
                       if mask.any() else None for j in metrics})

    report = {k: table(available[:, j], [j]) for j, k in enumerate(CATEGORIES)}
    report["common"] = table(available[:, :2].all(1), [0, 1])
    report["three_way"] = table(available[:, 2:].all(1), [0, 2, 3])
    informative = available[:, 0]
    if informative.any():
        x = a[informative, 0]
        delta = x[:, 2:4]-x[:, :1]
        keys, labels, weights = np.unique(np.asarray(groups)[informative], return_inverse=True, return_counts=True)
        summed = np.stack([delta[labels == j].sum(0) for j in range(len(keys))])
        pick = np.random.default_rng(371211).integers(len(keys), size=(10000, len(keys)))
        resamples = summed[pick].sum(1)/weights[pick].sum(1)[:, None]
        report["intervals"] = {k: dict(delta=float(v), ci=bound) for k, v, bound in zip(
            METHODS[2:4], delta.mean(0), np.quantile(resamples, [.025, .975], axis=0).T.tolist(), strict=True)}
    report["counts"] = {k: np.sum([r[k] for r in rows], axis=0).tolist() for k in rows[0] if k != "auc"}
    return report


def panel(part: str, verify: bool) -> dict:
    """Only access explicitly assigned starts and already verified records."""
    import h5py
    import hdf5plugin  # noqa: F401
    from experiments import mqr_jepa_scene_ranking as source

    root, cache = source.paths(argparse.Namespace(part=part, pilot=0))
    ref = signed(root/"audit.json")
    parent = signed(root/"submitted.json")
    spec = read(root/"design.json")
    check(sha(root/"submitted.json") == ref["submitted"] and sha(root/"design.json") == parent["design"]
          and spec["part"] == part and spec["methods"][:2] == list(METHODS[:2])
          and len(spec["selection"]) == ref["n"] == 50 and not spec["pilot"], "Wrong population")
    rows, targets = [], []
    with h5py.File(source.base.DATA, "r", swmr=True) as data:
        for j, (index, episode, step) in enumerate(spec["selection"]):
            k = f"{j:03d}"
            p, q = (root/group/(k+".json") for group in ("pools", "checks"))
            prior, outcome = signed(p), signed(q)
            check(parent["pools"][k] == sha(p) and prior["design"] == parent["design"] and prior["slot"] == j
                  and ref["checks"][k] == sha(q) and outcome["slot"] == j and outcome["parent"] == ref["submitted"],
                  "Mismatched branch")
            check(data["episode_idx"][index+25] == episode and data["step_idx"][index+25] == step+25,
                  "Different goal")
            target = data["state"][index+25]
            targets.append(target)
            def load(suffix, stamps):
                return source.archive.retrieve(cache/f"{k}-{suffix}.npz", stamps)
            rows.append(row(load("last", prior["arrays"]), load("scored", parent["scores"][k]),
                            load("branches", outcome["arrays"]), target, verify))
    stats = summarize(rows, spec["groups"])
    check([r["positives"] for r in rows] == ref["counts"], "Different First hits")
    for j, name in enumerate(METHODS[:2]):
        history = ref["methods"][name]
        check(stats["counts"]["mean_won"][j] == history["success"]
              and stats["counts"]["top"][j] == history["top1"]
              and abs(stats["counts"]["selected"][j]/1500.-history["elite"]) < 1.e-13
              and abs(stats["first"]["first"][name]-history["auc"]) < 1.e-13, "Parent score mismatch")
    return dict(source=sha(root/"audit.json"), targets=digest(np.stack(targets)), **stats,
                outcomes=[{k: r[k] for k in ("positives", "terminal")} for r in rows])


def main() -> None:
    from experiments.mqr_jepa_scene_ranking import seal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record = dict(code=sha(Path(__file__)), protocol=sha(Path(__file__).with_name(
        "mqr_jepa_scene_passage_protocol.md")), tests=sha(ROOT/"test_mqr_jepa_scene_passage.py"),
        methods=list(METHODS), panels={part: panel(part, args.verify) for part in ("dev", "public")})
    seal(OUT, record, args.verify)
    print("Checked first passage and endpoint labels on both PushT candidate panels")


if __name__ == "__main__":
    main()
