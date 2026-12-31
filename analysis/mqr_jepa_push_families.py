"""Recount scene-clustered PushT contrasts without changing a single action or outcome."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_families as run


def exact(values: list[int]) -> float:
    """Two-sided sign randomization over complete groups with optional zero totals."""
    if not all(type(v) is int for v in values):
        raise ValueError("Integer gains only")
    threshold = abs(sum(values))
    if not threshold:
        return 1.
    mass = Counter({0: 1})
    for v in values:
        if v:
            updated = Counter()
            for j, count in mass.items():
                updated[j+v] += count
                updated[j-v] += count
            mass = updated
    count = 2**sum(v != 0 for v in values)
    check(sum(mass.values()) == count, "Sign count mismatch")
    return sum(c for j, c in mass.items() if abs(j) >= threshold) / count


def holm(rows: list) -> None:
    prior = 0.
    for i, v in enumerate(sorted(rows, key=lambda a: a["p"])):
        prior = min(1., max(prior, v["p"]*(len(rows)-i)))
        v["holm"] = prior


def paired(a: np.ndarray, b: np.ndarray, key: np.ndarray) -> dict:
    """A cluster contains all recorded steps and all weights for one initial layout."""
    if (b.shape != a.shape or a.ndim != 2 or key.shape != (a.shape[1],) or not a.size
            or not np.isin(a, (0, 1)).all() or not np.isin(b, (0, 1)).all()):
        raise ValueError("Unmatched outcomes")
    delta = a.astype(int)-b.astype(int)
    family, index = np.unique(key, return_inverse=True)
    series = np.bincount(index, weights=delta.sum(0)).astype(int)
    size = np.bincount(index)*len(a)
    check(series.sum() == delta.sum() and size.sum() == delta.size, "Broken paired grouping")
    rng = np.random.default_rng(538021)
    draw = rng.integers(len(family), size=(10000, len(family)))
    mean = series/size
    def ci(x):
        return np.quantile(x, [.025, .975]).tolist()
    return dict(n=a.size, different=int((series != 0).sum()), groups=len(family),
                saved=int((delta > 0).sum()), lost=int((delta < 0).sum()), net=int(delta.sum()),
                mean=float(delta.mean()), ci=ci(series[draw].sum(1)/size[draw].sum(1)),
                macro=float(mean.mean()), macro_ci=ci(mean[draw].mean(1)),
                won=int((series > 0).sum()), lost_groups=int((series < 0).sum()),
                gain=series.tolist(), count=size.tolist(), keys=family.tolist(), p=exact(series.tolist()))


def panel(old: dict, key: str, starts: np.ndarray, labels: np.ndarray) -> dict:
    if key in run.PANELS:
        src = old["panels"][key]
        rows = sorted(old["records"][key], key=lambda v: (v["weight"], v["draw"], v["slot"]))
        check(np.array_equal(np.array([(v["source"], v["start"]) for v in rows]), np.tile(starts, (3, 1))),
              "Mismatched INTACT rows")
        y = {k: np.array([r["arms"][k]["success"] for r in rows]).reshape(3, -1) for k in src["counts"]}
        check(all(y[k].sum() == v["success"] for k, v in src["counts"].items()), "Changed outcomes")
        family = {k: v for k, v in src["paired"].items()}
        check(len(family) == 14, "Changed INTACT family")
    else:
        src = signed(run.base.OUT / key / "audit.json")
        y = {k: (np.array(v["first"]) > 0)[None] for k, v in src["methods"].items()}
        check(all(y[k].sum() == v["success"] for k, v in src["methods"].items()), "Changed LeWM results")
        family = {"spectrum-"+k: v for k, v in src["contrasts"].items()}
        check(len(family) == 2, "Changed LeWM family")
    output = {}
    for name, reference in family.items():
        a, b = name.split("-")
        q = paired(y[a], y[b], labels)
        check(all(q[t] == reference[t] for t in ("saved", "lost")), "Pairing changed")
        output[name] = q
    return output


def key(row: np.ndarray) -> tuple:
    return tuple(map(float, row))


def verify(f, raw: dict, old: dict) -> dict:
    support, obj, used, public, groups, length, offset = run.sources(f, old)
    states = {}
    for j in used:
        data = f["state"][int(offset[j]):int(offset[j]+length[j])]
        check(data.shape == (length[j], 7) and np.isfinite(data).all()
              and raw["archive"][str(j)] == digest(data), "Changed permitted recording")
        states[int(j)] = data
    initials = {k: key(v[0]) for k, v in states.items()}
    unique = sorted(set(initials.values()))
    index = {z: i for i, z in enumerate(unique)}
    membership = {j: index[x] for j, x in initials.items()}
    counts = Counter(membership[j] for j in support)
    check(len(counts) == len(unique) == 185 and sorted(counts) == list(range(185))
          and raw["inventory"] == [[int(j), membership[j], int(length[j])] for j in used]
          and raw["initial"] == digest(np.stack([states[j][0] for j in used])), "Mismatched family keys")
    lengths = defaultdict(set)
    for j, group in membership.items():
        lengths[group].add(int(length[j]))
    excluded = sorted({membership[j] for j in public})
    remaining = sorted(set(counts)-set(excluded))
    rng = np.random.default_rng(538023)
    rng.shuffle(remaining)
    roles = dict(excluded=excluded, fit=remaining[:84], calibration=remaining[84:96], diagnostic=remaining[96:])
    allocations = {k: [int(j) for j in support if membership[j] in v] for k, v in roles.items()}
    check(roles == raw["roles"] and allocations == raw["allocated"] and len(excluded) == 77,
          "Wrong out-of-group allocation")
    refs = {}
    for name, rows in (("lewm", [(e, t) for e in support for t in range(length[e]-25)]),
                       ("intact", [(e, t+k) for e, t in obj for k in range(5, 26, 5)])):
        candidates = defaultdict(list)
        exact = [set(), set(), set()]
        for j, t in rows:
            a, b = states[j][t], states[j][t+25]
            candidates[membership[j], t].append((a, b))
            x, y = a.tobytes(), b.tobytes()
            exact[0].add(x)
            exact[1].add(y)
            exact[2].add(x+y)
        refs[name] = candidates, exact
    summary, tags = {}, {}
    for name, starts in groups.items():
        points = raw["samples"][name]
        candidates, exact = refs["intact" if name in run.PANELS else "lewm"]
        actual = np.stack([states[e][[t, t+25]] for e, t in starts])
        check(digest(actual) == points["pairs"], "Different physical pair")
        rows = np.asarray(points["rows"])
        keys = np.array([membership[j] for j, _ in starts])
        counts = Counter(membership[j] for j in (obj[:, 0] if name in run.PANELS else support))
        other = np.zeros(3, int)
        for r, (j, t), g, (a, b) in zip(rows, starts, keys, actual, strict=True):
            local = np.array(candidates[g, t], dtype=float).reshape(-1, 2, 7)
            same = np.all(local == (a, b), axis=-1)
            distance = np.square(local[..., :4] - np.stack([a[:4], b[:4]])).sum(-1).max(1)
            angle = local[..., 4] - np.array([a[4], b[4]])
            gap = np.abs(np.arctan2(np.sin(angle), np.cos(angle))).max(1)
            check(list(r) == [j, t, g, counts[g], len(local), same[:, 0].sum(), same[:, 1].sum(),
                             same.all(1).sum(), ((distance < 25) & (gap < np.pi/36.)).sum(),
                             ((distance < 400) & (gap < np.pi/9.)).sum()], "Incorrect pair count")
            before, after = a.tobytes(), b.tobytes()
            other += [before in exact[0], after in exact[1], before+after in exact[2]]
        k = np.unique(keys)
        tags[name] = set(k)
        entry = dict(n=len(starts), videos=len(set(starts[:, 0])), families=len(k),
                     family_time=len(set(zip(keys, starts[:, 1]))),
                     unique_start=len(np.unique(actual[:, 0], axis=0)), unique_pair=len(np.unique(actual, axis=0)),
                     overlap=dict(zip(raw["design"]["columns"][3:], (rows[:, 3:] > 0).sum(0).tolist())),
                     exact_any_time=other.tolist())
        if name in ("public", "dev", *run.PANELS):
            entry["tests"] = panel(old, name, starts, keys)
        summary[name] = entry
    for k in ("public", "dev"):
        holm(list(summary[k]["tests"].values()))
    holm([v for k in run.PANELS for v in summary[k]["tests"].values()])
    return dict(n=len(states), families=len(unique), block_equivalent=len({v[2:5] for v in unique}) == len(unique),
                multiple_lengths=sum(len(v) != 1 for v in lengths.values()),
                divisions={k: [len(roles[k]), len(v)] for k, v in allocations.items()},
                panels=summary, shared={a+"-"+b: len(tags[a] & tags[b]) for a, b in combinations(tags, 2)})


def main() -> None:
    args = run.options()
    submitted = run.OUT/"submitted.json"
    record = signed(submitted)
    check(record["design"] == run.design(), "Changed audit code or source")
    old = run.load()
    with h5py.File(run.base.DATA, "r", swmr=True) as f:
        result = verify(f, record, old)
    run.base.seal(run.OUT / "audit.json", dict(submitted=sha(submitted), **result), args.verify)
    print("Verified grouped controls", len(result["panels"]), flush=True)


if __name__ == "__main__":
    main()
