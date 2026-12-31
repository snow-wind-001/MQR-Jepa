"""Partition the push archive by equal initial physical states, without reading evaluation images."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import BASE, sha, signed
from experiments import mqr_jepa_lewm_pusht as base

OUT = base.OUT / "families"
STUDY = BASE / "e1_development/pusht-predictor"
REPEAT = STUDY / "joint/feedback/repeat"
INNOVATION = STUDY / "innovation"
PANELS = ("published", "novel")
EXT = ("public", "dev", "pilot", "stream")
SEED = 538023


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def assignment(initial: np.ndarray, excluded: np.ndarray, sizes: tuple[int, int, int],
               seed: int = SEED) -> tuple[np.ndarray, dict]:
    """Assign entire equal-state groups, never individual variants of a held-out state."""
    if (initial.ndim != 2 or initial.shape[1] != 7 or not np.isfinite(initial).all()
            or excluded.ndim != 1 or excluded.dtype.kind not in "iu"
            or (excluded < 0).any() or (excluded >= len(initial)).any()
            or len(sizes) != 3 or any(type(n) is not int or n <= 0 for n in sizes)):
        raise ValueError("Invalid archive mapping or split size")
    unique, inverse = np.unique(initial, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    forbidden = np.unique(inverse[excluded])
    allowed = np.setdiff1d(np.arange(len(unique)), forbidden)
    if sum(sizes) != len(allowed):
        raise ValueError("Every remaining family must have one role")
    order = np.random.default_rng(seed).permutation(allowed)
    x, y, z = np.split(order, np.cumsum(sizes[:2]))
    return inverse, dict(fit=x.tolist(), calibration=y.tolist(), diagnostic=z.tolist(), excluded=forbidden.tolist())


def near(a: np.ndarray, b: np.ndarray, ratio: float) -> np.ndarray:
    """Check both endpoints against the same reference, ignoring velocity like the native task."""
    if (b.ndim != 3 or b.shape[1:] != (2, 7) or a.shape != (2, 7) or not 0 < ratio <= 1.
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected matched start/goal pairs")
    delta = b.astype(float) - a.astype(float)
    pos = np.linalg.norm(delta[..., :4], axis=-1)
    angle = np.abs((delta[..., 4]+np.pi) % (2.*np.pi)-np.pi)
    return ((pos < ratio*20.) & (angle < ratio*np.pi/9.)).all(1)


def origins(earlier: dict) -> dict:
    out = {}
    for k in PANELS:
        axes = {}
        for v in earlier["records"][k]:
            slot = v["draw"], v["slot"]
            point = v["source"], v["start"]
            check(axes.setdefault(slot, point) == point, "Weights used different starts")
        out[k] = np.asarray([axes[j] for j in sorted(axes)])
        check(len(out[k]) == (300 if k == "published" else 2400), "Changed evaluation rows")
    return out


def sources(f, earlier: dict) -> tuple:
    training, held = base.restrictions()
    length, offset = f["ep_len"][:].astype(np.int64), f["ep_offset"][:]
    ids = np.repeat(np.arange(len(length)), length)
    times = np.arange(len(ids)) - offset[ids]
    selections = base.selection(ids, times, length, held)
    public = np.unique(np.concatenate([v[:, 1] for v in selections.values()]))
    support = np.setdiff1d(training, public)
    for k in ("public", "dev"):
        loc = base.OUT / k
        design = read(loc / "design.json")
        check(design["selection"] == selections[k].tolist() and
              len(support) == design["common"]["videos"] == 4082 and
              design["common"]["archive"]["bytes"] == base.DATA.stat().st_size
              and digest(length) == design["common"]["archive"]["lengths"]
              and signed(loc / "audit.json")["submitted"] == sha(loc / "submitted.json")
              and signed(loc / "submitted.json")["design"] == sha(loc / "design.json"),
              "Different LeWM test data")
    batch = read(base.OUT / "stream/design.json")
    additional = np.asarray(batch["selections"]).reshape(-1, 3)
    check(len(np.unique(additional[:, 1])) == len(additional) == 600
          and not np.intersect1d(additional[:, 1], np.r_[training, public]).size, "Changed stream inputs")
    selections["stream"] = additional
    previous = origins(earlier)
    groups = {k: x[:, 1:] for k, x in selections.items()} | previous
    inputs = read(INNOVATION / "clips.json")
    obj = np.asarray(inputs["windows"][:inputs["splits"]["fit"]])
    check(len(obj) == 4075 and set(obj[:, 0]).issubset(training)
          and not np.intersect1d(training, np.concatenate([x[:, 0] for x in previous.values()])).size,
          "Unexpected INTACT source")
    used = np.unique(np.concatenate([support, obj[:, 0], *[x[:, 0] for x in groups.values()]]))
    check(not np.intersect1d(used, held).size and (used >= 0).all() and (used < len(length)).all()
          and all(((x[:, 1] >= 0) & (x[:, 1]+25 < length[x[:, 0]])).all() for x in groups.values())
          and np.all(obj[:, 1]+50 < length[obj[:, 0]]), "Unpermitted archive access")
    return support, obj, used, public, groups, length, offset


def compare(states: dict, pairs: np.ndarray, keys: dict, support: np.ndarray,
            begins: dict | None) -> tuple:
    by_group = defaultdict(list)
    for j in support:
        by_group[keys[j]].append(j)
    decisions, references = [], []
    for j, t in pairs:
        key = keys[j]
        same = by_group[key]
        permitted = [k for k in same if t+25 < len(states[k]) and
                     (begins is None or t-begins[k] in (5, 10, 15, 20, 25))]
        real = states[j][[t, t+25]]
        ref = np.asarray([states[k][[t, t+25]] for k in permitted], dtype=real.dtype).reshape(-1, 2, 7)
        exact = (ref == real).all(2)
        decisions.append([int(j), int(t), int(key), len(same), len(ref), int(exact[:, 0].sum()),
                          int(exact[:, 1].sum()), int(exact.all(1).sum()), int(near(real, ref, .25).sum()),
                          int(near(real, ref, 1.).sum())])
        references.append(real)
    return np.asarray(decisions), np.asarray(references)


def load() -> dict:
    old = signed(REPEAT / "outcomes.json")
    check(old["receipt"] == sha(REPEAT / "receipts.json")
          and signed(REPEAT / "receipts.json")["design"] == sha(REPEAT / "design.json")
          and sha(INNOVATION / "clips.json") ==
          "81ad13c8c1ba9c02ec602daf54acab27d7a1673176be694a9be19f314b004b7f", "Mismatched earlier studies")
    return old


def design() -> dict:
    paths = (Path(__file__), Path(base.__file__), ROOT / "analysis/mqr_jepa_push_families.py",
             ROOT / "test_mqr_jepa_push_families.py", ROOT / "analysis/mqr_jepa_push_families_protocol.md",
             REPEAT / "outcomes.json", INNOVATION / "clips.json", STUDY / "clips.json",
             base.OUT / "stream/design.json", base.OUT / "dev/audit.json", base.OUT / "public/audit.json",
             base.HOME / "meta/verified-pusht.json")
    return dict(files={str(x.relative_to(ROOT)): sha(x) for x in paths}, seed=SEED,
                columns=["episode", "offset", "family", "same_initial", "same_time", "exact_start",
                         "exact_goal", "exact_pair", "near_pair", "task_pair"])


def main() -> None:
    args = options()
    spec, old = design(), load()
    with h5py.File(base.DATA, "r", swmr=True) as f:
        support, obj, used, public, groups, length, offset = sources(f, old)
        # Only read audit states in the explicit allowlist, without rendering any windows.
        states = {j: f["state"][offset[j]:offset[j]+length[j]] for j in used}
    initial = np.stack([a[0] for a in states.values()])
    family, roles = assignment(initial, np.flatnonzero(np.isin(used, public)), (84, 12, 12))
    keys = dict(zip(used, family, strict=True))
    mapping = np.c_[used, family, length[used]]
    fit = {k: [int(j) for j in support if keys[j] in ids] for k, ids in roles.items()}
    snapshots = {}
    starts = dict(obj)
    for k in EXT + PANELS:
        decision, pairs = compare(states, groups[k], keys, support if k in EXT else obj[:, 0],
                                  None if k in EXT else starts)
        snapshots[k] = dict(rows=decision.tolist(), pairs=digest(pairs))
    result = dict(design=spec, inventory=mapping.tolist(), initial=digest(initial), roles=roles,
                  allocated=fit, samples=snapshots, archive={str(k): digest(v) for k, v in states.items()})
    base.seal(OUT / "submitted.json", result, args.verify)
    print("Submitted grouped origins", len(family), flush=True)


if __name__ == "__main__":
    main()
