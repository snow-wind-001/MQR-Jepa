"""Additional diagnostics on signed Reacher executions, separating amplitude, fitting and retrieval."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_keys as probe
from analysis.mqr_jepa_intact_audit import check, digest
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_key_control as run

OUT = run.base.native.OUT/"key_control"/"diagnostics.json"


def matched(root: Path, cache: Path, name: str, summary: dict) -> dict:
    path = root/"checks"/(name+".json")
    row = signed(path)
    check(sha(path) == summary["checks"][name] and row["plan"] == sha(root/"plans"/(name+".json"))
          == signed(root/"submitted.json")["panels"][name], "Changed execution")
    x = run.archive.retrieve(cache/(name+"-execution.npz"), row["trace"])
    check(row["first"] == x["first"].tolist(), "Mismatched hits")
    return x


def peak(actions: np.ndarray, first: np.ndarray, k: int) -> np.ndarray:
    """Largest physical command change per live episode, before either run has stopped."""
    duration = np.where(first > 0, first, 50)
    common = np.arange(50) < np.minimum(duration, duration[k])[:, :, None]
    u = actions.astype(float).clip(-1., 1.)
    return np.where(common, np.linalg.norm(u-u[k], axis=3), 0.).max(-1)


def effects(first: np.ndarray, actuated: np.ndarray, i: int, k: int, live: np.ndarray) -> dict:
    d = (first[i] > 0).astype(int)-(first[k] > 0).astype(int)
    x = actuated[k, live]
    return dict(success=int((first[k] > 0).sum()), saved=int((d > 0).sum()), lost=int((d < 0).sum()),
                first=int((first[i] != first[k]).sum()), active=int((x > 0.).sum()),
                above_1e_4=int((x > 1.e-4).sum()), median=float(np.median(x)), maximum=float(x.max()),
                p=exact(d))


def exact(change: np.ndarray) -> float:
    from analysis.mqr_jepa_marker_panel import exact as flip
    return flip(change.tolist())


def control() -> dict:
    parent, base = run.base.paths(0)
    root, cache = run.paths(0)
    a, b = signed(parent/"audit.json"), signed(root/"audit.json")
    original, revised = [], []
    for j in range(10):
        x = matched(parent, base, str(j), a)
        y = matched(root, cache, str(j), b)
        for index, name in enumerate(("original", "ring")):
            for field in ("sent", "first"):
                check(np.array_equal(x[field][a["names"].index(name)], y[field][index]),
                      "Unmatched primary policy")
        original.append(x)
        revised.append(y)
    names = a["names"]+["refit_"+k for k in b["names"][2:]]
    def merge(name):
        return np.concatenate([np.concatenate([x[name], y[name][2:]]) for x, y in
                               zip(original, revised, strict=True)], axis=1)
    first, sent = merge("first"), merge("sent")
    i = names.index("ring")
    live = (first[0] == 0) | (first[0] > 25)
    limit = (np.abs(sent[0, :, :25]) > 1.).any((1, 2))
    check(np.array_equal(limit, np.concatenate([x["clipped"] for x in original])), "Changed clipping")
    groups = {}
    for label, flag in (("over", limit), ("inside", ~limit)):
        mask = flag & live
        left, right = first[i, mask] > 0, first[0, mask] > 0
        groups[label] = dict(n=int(mask.sum()), old=int(right.sum()), new=int(left.sum()),
                             saved=int((left & ~right).sum()), lost=int((right & ~left).sum()))
        for method, win in (("ring", left), ("original", right)):
            raw = a["panels"]["repeat"]["models"][method]["groups"][label]
            check(raw["n"] == mask.sum() and raw["success"] == win.sum(), "Inverted clipping categories")
    delta = peak(sent, first, i)
    rows = {name: effects(first, delta, i, k, live) for k, name in enumerate(names)}
    for index, table in enumerate((a, b)):
        for k, r in table["panels"]["repeat"]["comparisons"].items():
            q = rows[("refit_" if index else "")+k]
            check((q["saved"], q["lost"], q["active"], q["p"]) == (r["saved"], r["lost"], r["force"], r["p"]),
                  "Physical effect mismatch")
    pairs = [("endpoint", "recent"), ("terminal", "last")]
    pairs += [(kind, "refit_"+kind+"_"+mode) for kind in ("gru", "add") for mode in ("offline", "time")]
    supplementary = {}
    for left, right in pairs:
        k = names.index(left)
        supplementary[left+"-"+right] = effects(first, peak(sent, first, k), k, names.index(right), live)
    adj = probe.ref.holm({k: r["p"] for k, r in supplementary.items()})
    for k, p in adj.items():
        supplementary[k]["holm"] = p
    final = first[i, (first[0] == 0) & (first[i] > 0)]
    timing = {name: [int(np.count_nonzero((first[k] > 0) & (first[k] <= tick))) for tick in range(1, 51)]
              for k, name in ((0, "original"), (i, "ring"))}
    return dict(parents=[sha(f/"audit.json") for f in (parent, root)], rows=rows, n=first.shape[1],
                survivors=int(live.sum()), cap=int((np.linalg.norm(np.concatenate(
                    [v["impulse"][i] for v in original]), axis=1) >= .6).sum()), groups=groups,
                pairs=supplementary, last_five=int((final >= 46).sum()), last=int((final == 50).sum()),
                timing=timing)


def keys() -> dict:
    parent, pc = run.fits.training.paths(0)
    root, cache = run.fits.paths(0)
    audit = signed(root/"audit.json")
    cfg = probe.read(root/"design.json")
    data = run.fits.training.Dataset(0, cfg["gpu"])
    std = probe.ref.fit_stats(data.load("fit"))[-1]
    dev = data.load("dev")
    x = probe.ref.history(dev)
    diff = np.diff(np.concatenate((x["start"][:, None], x["prediction"]), 1), axis=1)
    u = x["commands"].clip(-1., 1.).reshape(-1, 5, 5, 2).mean(2)
    energy = (np.square(diff).sum(-1)/384.+np.square(u).sum(-1)/4.).cumsum(1)
    a, b = np.sqrt(1.+energy[:, :4]), np.sqrt(1.+energy[:, 4:])
    formula = ((np.arange(1, 5)/5.+1.-1./a+(a-1.)/b)/(3.-2./b)).clip(-1., 1.)
    error = float(abs(formula-probe.beta(x, "full")).max())
    check(error < 1.e-12, "Origin-aligned memory differs from energy-only identity")
    tests = {}
    for kind in ("gru", "add"):
        for key in ("offline", "time"):
            rows = []
            for seed in cfg["seeds"]:
                _, old = run.fits.original(0, seed, kind)
                before = run.archive.retrieve(pc/(old["key"]+"-ring.npz"), old["results"]["ring"])
                name = f"{seed}-{kind}_{key}"
                stamp = root/"checks"/(name+".json")
                p = root/"fits"/(name+".json")
                check(audit["checks"][name] == sha(stamp) and signed(stamp)["parent"] == sha(p), "Stale refit")
                after = run.archive.retrieve(cache/(name+"-out.npz"), signed(p)["result"])
                d, r = (probe.ref.score(v, dev, std)[1] for v in (before, after))
                check(digest(d) == signed(parent/"checks"/(old["key"]+".json"))["results"][kind]["paired"]
                      and digest(r) == signed(stamp)["paired"], "Prediction scores changed")
                rows.append(d-r)
            for j, endpoint in enumerate(("near", "far")):
                tests[kind+"-"+key+"-"+endpoint] = np.mean(rows, 0)[:, j]
    result = probe.ref.paired(np.stack(list(tests.values()), 1), pilot=0)
    adj = probe.ref.holm(dict(zip(tests, result["p"].tolist(), strict=True)))
    return dict(energy_error=error, n=len(diff), parent=sha(root/"audit.json"),
                comparisons={k: dict(delta=float(result["mean"][j]), p=float(result["p"][j]),
                                     interval=result["ci"][j].tolist(), holm=adj[k]) for j, k in enumerate(tests)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run.seal(OUT, dict(code=sha(Path(__file__)), predictions=keys(), control=control()), args.verify)
    print("Checked temporal effects and motor magnitudes")
