"""Assess the proxy controlling growth using only previously scored development runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_growth_anchor as raw, mqr_jepa_growth_stream as hard
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_growth_anchor as experiment

OUTPUT = experiment.frames.OUT/"growth_proxy.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_growth_proxy_protocol.md"
PAIRS = {"second_raw": ("raw.two", "raw.masked"), "second_hard": ("hard.two", "hard.masked"),
         "release": ("raw.dynamic", "hard.dynamic"), "residual": ("raw.dynamic", "raw.predicted"),
         "rotation": ("raw.dynamic", "raw.basic"), "deployment": ("raw.dynamic", "raw.masked")}


def matching(a: np.ndarray, b: np.ndarray) -> dict:
    """Direction of agreement excluding zeros; an exact tie or |difference| <1e-12 is neutral."""
    check(a.shape == b.shape and a.ndim == 1 and np.isfinite(a+b).all(), "Bad evidence")
    az = np.abs(a) < 1.e-12
    bz = np.abs(b) < 1.e-12
    same = ((a > 0) == (b > 0)) & ~az & ~bz
    mismatch = ~same & ~az & ~bz
    return dict(total=len(a), correct=int(same.sum()), wrong=int(mismatch.sum()),
                tied_left=int((az & ~bz).sum()), tied_right=int((bz & ~az).sum()), both_tied=int((az & bz).sum()))


def loss(u: np.ndarray, v: np.ndarray, w: np.ndarray, scale: float) -> np.ndarray:
    """Return separate, paired visual and command-coordinate squared errors."""
    diff = u.astype(np.float64)-v
    return np.stack([np.mean(diff**2, axis=1), np.mean((diff@w)**2, axis=1)/(5.*scale)**2], 1)


def compare(rows: list) -> dict:
    live = [r for r in rows if r["first"] is not None]
    goal = [r for r in live if r["second"] is not None]
    a = np.array([r["first"] for r in live])
    b = np.array([r["second"] for r in goal])
    f = np.array([r["first"] for r in goal])
    check(len(live) and len(goal), "No live comparison")
    d = np.array([r["net"] for r in live])
    check(d.sum() == sum(r["net"] for r in rows), "Pre-replan gain")
    return dict(n=len(rows), eligible=len(live), complete=len(goal), actions=sum(r["changed"] for r in rows),
                rescued=int((d > 0).sum()), harmed=int((d < 0).sum()), net=int(d.sum()),
                first=a.mean(0).tolist(), first_common=f.mean(0).tolist(), second=b.mean(0).tolist(),
                first_to_second=matching(f.sum(1), b.sum(1)), first_to_control=matching(a.sum(1), d))


def transitions(blocks: list) -> dict:
    """Every lagged comparison stays in the same panel, weight and adjacent warm batches."""
    x, y, z = [], [], []
    for weight in (0, 42, 3072):
        group = sorted([r for r in blocks if r["weight"] == weight], key=lambda r: r["batch"])
        check([r["batch"] for r in group] == [1, 2, 3, 4, 5], "Changed stream")
        for p, q in zip(group, group[1:]):
            x.append(sum(p["first"]))
            y.append(sum(q["second"]))
            z.append(q["net"])
    return dict(first_to_second=matching(np.array(x), np.array(y)),
                first_to_control=matching(np.array(x), np.array(z)))


def audit() -> dict:
    sources, _ = experiment.history.old.regression.prior.inputs()
    stacks = {}
    for label, mod in (("hard", hard), ("raw", raw)):
        control = read(mod.OUTPUT)
        plans = read(mod.run.OUTPUT)
        check(control["code"] == experiment.e1.sha256_file(Path(mod.__file__)) and
              control["parent"] == experiment.e1.sha256_file(mod.run.OUTPUT) and
              plans["code"] == mod.run.versions(), "Changed growth run")
        index = {(r["weight"], r["draw"], r["slot"]): r for r in control["rows"]}
        check(len(index) == len(control["rows"]) == 3600, "Wrong panel size")
        stacks[label] = (mod, plans["panels"], control, index)
    out = {s: {k: [] for k in PAIRS} for s in ("validation", "replication")}
    for group, weight, keys in experiment.history.batches(sources):
        for j, key in enumerate(keys):
            meta = sources[key]
            data = experiment.enc.load(key, meta)
            scale = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
            ids = data["slots"][100:]
            live = np.flatnonzero(data["valid"][100:, -1])
            w = None
            contexts = {}
            for name, (impl, plans, report, index) in stacks.items():
                record = plans[key]
                a = impl.run.load(key, record["arrays"])
                check(record["batch"] == j and np.array_equal(ids, a["slots"]), "Wrong slots")
                check(w is None or np.array_equal(w, a["w"]), "Mismatched coordinate")
                w = a["w"]
                rows = [index[weight, meta["draw"], i] for i in range(100)]
                check(all((r["source"], r["start"]) == tuple(data["sources"][i]) and r["panel"] == group
                          for i, r in enumerate(rows)), "Mismatched origin")
                check(np.array_equal([i for i, r in enumerate(rows) if r["steps"] > 25], ids)
                      and np.array_equal([i for i, t in enumerate(ids) if rows[t]["steps"] == 50], live),
                      "Invalid censoring")
                for arm in ("dynamic", "two", "masked", "basic", "predicted"):
                    k = impl.run.ARMS.index(arm)
                    e1 = loss(data["start"][100:], a["first"][k, ids], w, scale)
                    e2 = loss(data["observed"][100+live, -1], a["second"][k, live], w, scale)
                    if j:
                        expected = report["checks"][key]["prior"][arm]
                        check(np.allclose(e1.sum(0), expected, rtol=1.e-9, atol=1.e-10), "Changed prediction score")
                    v = {}
                    for pos, row in enumerate(rows):
                        if row["steps"] <= 25:
                            v[pos] = (None, None, int(row["direct"]), None)
                        else:
                            n = int(np.searchsorted(ids, pos))
                            step = row["results"][arm]
                            cmd = a["physical"][k, n, :step["stop"]-25]
                            check(digest(cmd) == step["executed"], "Wrong intervention")
                            second = e2[np.searchsorted(live, n)] if j and n in live else None
                            v[pos] = (e1[n] if j else None, second, int(step["success"]), step["executed"])
                    contexts[name+"."+arm] = v
            for scope, (left, right) in PAIRS.items():
                for pos in range(100):
                    la, lb, lc, ld = contexts[left][pos]
                    ra, rb, rc, rd = contexts[right][pos]
                    check((la is None) == (ra is None) and (lb is None) == (rb is None) and
                          (lc == rc or ld != rd) and (la is not None or ld == rd), "Incomparable pair")
                    out[group][scope].append(dict(key=key, batch=j, weight=weight, slot=pos,
                                                   source=int(data["sources"][pos, 0]), net=lc-rc,
                                                   first=None if la is None else (ra-la).tolist(),
                                                   second=None if lb is None else (rb-lb).tolist(), changed=ld != rd))
    summary = {}
    for group, scopes in out.items():
        summary[group] = {}
        for scope, rows in scopes.items():
            check(len(rows) == 1800 and len({(r["source"], r["weight"]) for r in rows}) == 1800,
                  "Missing or repeated origin")
            current = compare(rows)
            blocks = []
            for w in (0, 42, 3072):
                for b in range(1, 6):
                    block = [r for r in rows if r["weight"] == w and r["batch"] == b]
                    blocks.append(dict(weight=w, batch=b, **compare(block)))
            current.update(blocks=blocks, next_batch=transitions(blocks),
                           paired_digest=digest(np.asarray([[r["source"], r["net"], r["changed"]]
                                                            for r in rows], dtype=np.int64)))
            current["discordant"] = [r for r in rows if r["net"]]
            summary[group][scope] = current
    files = (Path(__file__), PROTOCOL, hard.OUTPUT, raw.OUTPUT, experiment.enc.OUTPUT)
    return dict(inputs={p.name: experiment.e1.sha256_file(p) for p in files}, arms=PAIRS,
                summary=summary, scope="known_development_nominal_endpoint_diagnostics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    answer = audit()
    answer["arms"] = {k: list(pair) for k, pair in PAIRS.items()}
    experiment.frames.save(OUTPUT, answer, parser.parse_args().verify)
    print("Checked nominal and paired outcomes for 3600 source-weight combinations")
